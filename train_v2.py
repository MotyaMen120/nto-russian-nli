#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2: только mDeBERTa-v3 (NLI), вход = (пост, утверждение + ближайший "двойник"),
6 эпох, несколько сидов, случайная смена двойника при обучении (аугментация),
TTA по двум двойникам на инференсе, затем GBT-стэкинг + 3^n декодер.

Запуск:
  python train_v2.py --data_dir . --model_dir ./models_cache --seeds 2 --epochs 6
Кладите рядом solution.py и train_transformer_nli.py (из него берутся утилиты).
Чекпоинт: ckpt_v2.npz (после каждого фолда/сида) — можно прерывать и продолжать.
"""
import argparse, gc, time
from pathlib import Path
import numpy as np
import pandas as pd

import solution as sol
from train_transformer_nli import make_bucketed_batches, prevent_windows_sleep, run_gbt_and_decode

MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


def build_twins(df, groups):
    """Для каждой строки: ближайшие по sim_mat утверждения из её кластера (до 2)."""
    claims = df["claim"].tolist()
    tw1 = [""] * len(df)
    tw2 = [""] * len(df)
    for idxs, clusters, sim in groups:
        for cl in clusters:
            for i in cl:
                others = sorted([j for j in cl if j != i], key=lambda j: -sim[i, j])
                if others:
                    tw1[idxs[i]] = claims[idxs[others[0]]]
                if len(others) > 1:
                    tw2[idxs[i]] = claims[idxs[others[1]]]
    return tw1, tw2


def make_second(claim, twin, sep):
    if twin:
        return f"Утверждение: {claim} {sep} Похожее утверждение: {twin}"
    return f"Утверждение: {claim}"


def run_fold(model_path, tr, va, te, fold, seed, epochs, bs, ga, lr, max_len=512):
    """tr/va/te = dict(text=list, claim=list, tw1=list, tw2=list, y=array|None)"""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_cosine_schedule_with_warmup

    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda") if amp == torch.float16 else None

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=3, ignore_mismatched_sizes=True, local_files_only=True).float().to(dev)
    sep = tok.sep_token

    def encode(d, variant):
        sec = []
        for c, a, b in zip(d["claim"], d["tw1"], d["tw2"]):
            tw = a if variant == 0 else (b or a)
            sec.append(make_second(c, tw, sep))
        return tok(d["text"], sec, truncation="only_first", max_length=max_len)

    class DS(Dataset):
        def __init__(s, enc, y=None): s.enc, s.y = enc, y
        def __len__(s): return len(s.enc["input_ids"])
        def __getitem__(s, i):
            it = {k: v[i] for k, v in s.enc.items()}
            if s.y is not None: it["labels"] = int(s.y[i])
            return it

    coll = DataCollatorWithPadding(tok, pad_to_multiple_of=8)

    def predict(d):
        out = []
        for variant in (0, 1):
            enc = encode(d, variant)
            order = np.argsort([len(x) for x in enc["input_ids"]])
            sub = {k: [v[i] for i in order] for k, v in enc.items()}
            dl = DataLoader(DS(sub), batch_size=bs * 4, shuffle=False, collate_fn=coll)
            model.eval(); ps = []
            with torch.no_grad():
                for b in dl:
                    with torch.amp.autocast("cuda", dtype=amp):
                        lg = model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)).logits
                    ps.append(torch.softmax(lg.float(), -1).cpu().numpy())
            ps = np.vstack(ps); un = np.empty_like(ps); un[order] = ps
            out.append(un)
        return 0.5 * (out[0] + out[1])

    n = len(tr["text"])
    steps_ep = (n + bs - 1) // bs // ga
    total = max(1, steps_ep * epochs)
    # слоистый lr: энкодер меньше, голова больше
    head = [p for nme, p in model.named_parameters() if "classifier" in nme or "pooler" in nme]
    body = [p for nme, p in model.named_parameters() if not ("classifier" in nme or "pooler" in nme)]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 5}], weight_decay=0.01)
    sch = get_cosine_schedule_with_warmup(opt, int(0.1 * total), total)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    for ep in range(epochs):
        t0 = time.time(); model.train(); opt.zero_grad()
        rs = np.random.RandomState(seed * 100 + ep)
        # аугментация: на каждую эпоху для строки случайно берём двойника №1 или №2
        sec = []
        for c, a, b in zip(tr["claim"], tr["tw1"], tr["tw2"]):
            tw = b if (b and rs.rand() < 0.4) else a
            sec.append(make_second(c, tw, sep))
        enc = tok(tr["text"], sec, truncation="only_first", max_length=max_len)
        lens = np.array([len(x) for x in enc["input_ids"]])
        dl = DataLoader(DS(enc, tr["y"]), batch_sampler=make_bucketed_batches(lens, bs, seed * 100 + ep), collate_fn=coll)
        run = 0.0
        for st, b in enumerate(dl):
            with torch.amp.autocast("cuda", dtype=amp):
                lg = model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)).logits
                loss = lossf(lg.float(), b["labels"].to(dev)) / ga
            run += loss.item() * ga
            (scaler.scale(loss) if scaler else loss).backward()
            if (st + 1) % ga == 0 or (st + 1) == len(dl):
                if scaler: scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler: scaler.step(opt); scaler.update()
                else: opt.step()
                opt.zero_grad(); sch.step()
        print(f"  [seed {seed} fold {fold+1}/5] ep {ep+1}/{epochs} loss {run/len(dl):.4f} {time.time()-t0:.0f}s", flush=True)

    vp, tp = predict(va), predict(te)
    del model, opt, sch; gc.collect(); torch.cuda.empty_cache()
    return vp, tp


def main():
    prevent_windows_sleep()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="."); ap.add_argument("--model_dir", default="./models_cache")
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    a = ap.parse_args()
    mp = Path(a.model_dir) / MODEL.replace("/", "__")
    if not mp.exists(): raise FileNotFoundError(f"{mp}: сначала train_transformer_nli.py --download_only")

    d = Path(a.data_dir)
    train = pd.read_csv(d / "train.csv"); test = pd.read_csv(d / "test.csv")
    y = np.array([sol.LABEL2ID[l] for l in train["label"]])
    u = np.array(train["text"].unique()); rng = np.random.RandomState(sol.SEED); rng.shuffle(u)
    t2f = {t: i % 5 for i, t in enumerate(u)}
    folds = np.array([t2f[t] for t in train["text"]])

    X_tr, ad_tr, g_tr, *_ = sol.extract_all_features(train)
    X_te, ad_te, g_te, *_ = sol.extract_all_features(test)
    Xb_tr = np.hstack([X_tr, ad_tr, sol.extract_addon_v6(train, g_tr)])
    Xb_te = np.hstack([X_te, ad_te, sol.extract_addon_v6(test, g_te)])

    t1, t2 = build_twins(train, g_tr); e1, e2 = build_twins(test, g_te)
    TR = dict(text=train["text"].tolist(), claim=train["claim"].tolist(), tw1=t1, tw2=t2)
    TE = dict(text=test["text"].tolist(), claim=test["claim"].tolist(), tw1=e1, tw2=e2)
    sub = lambda D, idx: {k: [v[i] for i in idx] for k, v in D.items()}

    ck_path = Path("ckpt_v2.npz")
    if ck_path.exists():
        ck = np.load(ck_path); oof, tst, done = ck["oof"], ck["tst"], ck["done"]
    else:
        oof = np.zeros((a.seeds, len(train), 3)); tst = np.zeros((a.seeds, len(test), 3)); done = np.zeros((a.seeds, 5), bool)

    for s in range(a.seeds):
        for f in range(5):
            if done[s, f]: continue
            tri, vai = np.where(folds != f)[0], np.where(folds == f)[0]
            trd = sub(TR, tri); trd["y"] = y[tri]
            vp, tp = run_fold(mp, trd, sub(TR, vai), TE, f, sol.SEED + 17 * s + f, a.epochs, a.batch_size, a.grad_accum, a.lr)
            oof[s, vai] = vp; tst[s] += tp / 5.0; done[s, f] = True
            np.savez(ck_path, oof=oof, tst=tst, done=done)
            print(f"  seed {s} fold {f+1} val F1 {sol.macro_f1(y[vai], vp.argmax(1))[0]*100:.2f}", flush=True)

    o = oof.mean(0); t = tst.mean(0)
    print("OOF трансформер (усредн. по сидам):", round(sol.macro_f1(y, o.argmax(1))[0] * 100, 2))
    # стэкинг: вероятности трансформера идут в GBT признаками; прямой бленд отключён (вес на GBT = 1)
    run_gbt_and_decode(Xb_tr, Xb_te, o, t, o * 0, t * 0, y, folds, g_tr, g_te, test, "submission_v2.csv")


if __name__ == "__main__":
    main()
