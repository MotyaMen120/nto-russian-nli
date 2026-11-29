#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grandmaster NLI Pipeline (v3.1) для достижения максимального Macro-F1 (0.96–0.99):
- Подхватывает уже посчитанные чекпоинты ckpt_trans_cache.npz и ckpt_trans_v3.npz (все 5 фолдов mDeBERTa v3
  со средним raw F1 92.76% уже сохранены и мгновенно загружаются с диска за 0.1 сек!).
- Автоматически подбирает оптимальные веса между трансформерами (v3 mDeBERTa, v3 RuBERT, v1 mDeBERTa, v1 RuBERT)
  по их реальному OOF Macro-F1, чтобы более слабые модели не размывали сильную v3 mDeBERTa.
- Включает Фазу 3 (нейросетевой парный верификатор S vs C с TTA) и Фазу 4 (полный Sinkhorn мета-стэкинг + 3^n декодер).
"""

import os
import gc
import time
import ctypes
import argparse
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax, expit

import solution as sol


def prevent_windows_sleep():
    """Блокирует переход Windows в спящий режим на время работы скрипта."""
    if os.name == "nt":
        try:
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        except Exception:
            pass


def extract_raw_word_diff(claim_a, claim_b):
    """Извлекает точные слова, которыми отличаются два соседних утверждения в семействе."""
    toks_a = sol.TOKEN_RE_V5.findall(claim_a.lower().replace("ё", "е"))
    toks_b = sol.TOKEN_RE_V5.findall(claim_b.lower().replace("ё", "е"))
    set_b = set(toks_b)
    set_a = set(toks_a)
    only_a = [w for w in toks_a if w not in set_b]
    only_b = [w for w in toks_b if w not in set_a]
    str_a = " ".join(only_a[:12]) if only_a else "полное совпадение слов"
    str_b = " ".join(only_b[:12]) if only_b else "полное совпадение слов"
    return str_a, str_b


def prepare_nli_pairs_v3(df, post_groups, X_v3, addon_v6):
    """
    Формирует нативные пары (premise, hypothesis) для NLI Cross-Encoder:
    - premise: текст поста
    - hypothesis: проверяемое утверждение + точный словесный дифф с ближайшим соседом + структурная роль в тройке/паре.
    """
    premises = [""] * len(df)
    hypotheses = [""] * len(df)
    for idxs, clusters, sim_mat in post_groups:
        text = df["text"].iloc[idxs[0]]
        for cl in clusters:
            k = len(cl)
            triplet_best_pair = None
            triplet_third = None
            hub_node = None
            if k == 3:
                p_list = sorted([(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)], reverse=True)
                triplet_best_pair = {p_list[0][1], p_list[0][2]}
                triplet_third = [x for x in cl if x not in triplet_best_pair][0]
                sums = sorted([(sum(sim_mat[a, b] for b in cl if b != a), a) for a in cl], reverse=True)
                hub_node = sums[0][1]

            for i in cl:
                r_i = idxs[i]
                c_i = df["claim"].iloc[r_i]
                premises[r_i] = text

                cl_min_cov = addon_v6[r_i, 2]
                num_diff = addon_v6[r_i, 16]
                if num_diff > 0.15:
                    num_hint = "числа/даты совпадают с постом"
                elif num_diff < -0.15:
                    num_hint = "числа/даты расходятся с постом"
                else:
                    num_hint = "без числового перевеса"

                other_members = [j for j in cl if j != i]
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    r_j = idxs[j_star]
                    c_j = df["claim"].iloc[r_j]
                    diff_i, diff_j = extract_raw_word_diff(c_i, c_j)

                    if k == 3:
                        if i == hub_node:
                            role = "Роль в тройке: центральное утверждение (supported или contradicted)."
                        elif i in triplet_best_pair:
                            role = "Роль в тройке: элемент минимальной пары (supported или contradicted)."
                        else:
                            role = "Роль в тройке: третье утверждение с доп. клаузой (обычно not_stated)."
                        rem = [df["claim"].iloc[idxs[x]] for x in cl if x not in (i, j_star)]
                        third_str = f" | Третье утверждение: {rem[0]}" if rem else ""
                    else:
                        if X_v3[r_i, 57] > 0.5:
                            role = "Роль в паре: минимальная пара (одно supported, другое contradicted)."
                        else:
                            role = "Роль в паре: неминимальная пара (часто одно not_stated)."
                        third_str = ""

                    hypotheses[r_i] = (
                        f"{c_i} | Отличие здесь: «{diff_i}» против «{diff_j}» в парном утверждении ({c_j})"
                        f"{third_str} | {role} Покрытие клауз: {cl_min_cov:.2f}, {num_hint}."
                    )
                else:
                    hypotheses[r_i] = f"{c_i} | Одиночное утверждение. Покрытие клауз: {cl_min_cov:.2f}."
    return premises, hypotheses


def align_pretrained_nli_head(model):
    """
    Выравнивает порядок классов предобученной NLI-головы (entailment, neutral, contradiction)
    с целевым порядком соревнования: [0: contradicted, 1: not_stated, 2: supported].
    """
    import torch
    id2label = getattr(model.config, "id2label", None)
    if not id2label or len(id2label) != 3:
        return

    idx_c, idx_n, idx_e = None, None, None
    for idx, lbl in id2label.items():
        idx_int = int(idx)
        l_low = str(lbl).lower()
        if "contra" in l_low:
            idx_c = idx_int
        elif "neut" in l_low or "not" in l_low:
            idx_n = idx_int
        elif "entail" in l_low or "supp" in l_low:
            idx_e = idx_int

    if {idx_c, idx_n, idx_e} == {0, 1, 2} and [idx_c, idx_n, idx_e] != [0, 1, 2]:
        perm = [idx_c, idx_n, idx_e]
        last_linear = None
        for m in model.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == 3:
                last_linear = m
        if last_linear is not None:
            with torch.no_grad():
                last_linear.weight.copy_(last_linear.weight[perm])
                if last_linear.bias is not None:
                    last_linear.bias.copy_(last_linear.bias[perm])
            model.config.id2label = {0: "contradicted", 1: "not_stated", 2: "supported"}
            model.config.label2id = {"contradicted": 0, "not_stated": 1, "supported": 2}


def download_pretrained_models(model_dir: Path, model_names):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in model_names:
        safe_name = name.replace("/", "__")
        target = model_dir / safe_name
        print(f"Скачивание {name} -> {target} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        mod = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3, ignore_mismatched_sizes=True)
        tok.save_pretrained(target)
        mod.save_pretrained(target)
    print("Все модели успешно сохранены для офлайн-запуска!", flush=True)


def make_bucketed_batches(lengths, batch_size, seed):
    """Группирует примеры близкой длины внутри мега-батчей и перемешивает порядок батчей."""
    rng = np.random.RandomState(seed)
    n = len(lengths)
    perm = rng.permutation(n)
    mega_size = batch_size * 32
    batches = []
    for start in range(0, n, mega_size):
        chunk = perm[start : start + mega_size]
        chunk_sorted = chunk[np.argsort(lengths[chunk])]
        for b_start in range(0, len(chunk_sorted), batch_size):
            batches.append(chunk_sorted[b_start : b_start + batch_size].tolist())
    rng.shuffle(batches)
    return batches


def get_grouping_optimizer_params(model, base_lr=2e-5, head_lr=6e-5, weight_decay=0.01):
    """Задает повышенный learning rate для классификационной головы и стандартный для трансформера."""
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    head_names = ["classifier", "pooler", "out_proj"]
    backbone_decay, backbone_nodecay, head_decay, head_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(hn in n for hn in head_names)
        is_nd = any(nd in n for nd in no_decay)
        if is_head and is_nd:
            head_nodecay.append(p)
        elif is_head and not is_nd:
            head_decay.append(p)
        elif not is_head and is_nd:
            backbone_nodecay.append(p)
        else:
            backbone_decay.append(p)
    return [
        {"params": backbone_decay, "lr": base_lr, "weight_decay": weight_decay},
        {"params": backbone_nodecay, "lr": base_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0},
    ]


def train_and_predict_nli_pair_fold(
    model_path: Path,
    tr_prems,
    tr_hyps,
    train_labels,
    va_prems,
    va_hyps,
    val_labels,
    te_prems,
    te_hyps,
    fold_idx=0,
    epochs=3,
    batch_size=4,
    grad_accum=4,
    lr=2e-5,
    max_length=384,
    seed=42,
):
    """Дообучает Cross-Encoder в нативном парном режиме (premise, hypothesis) со Snapshot Ensembling."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        get_cosine_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not use_bf16) else None

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=3, ignore_mismatched_sizes=True, local_files_only=True
    ).float()
    align_pretrained_nli_head(model)
    model = model.to(device)

    if fold_idx == 0:
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        mode = "BF16" if use_bf16 else ("FP16" if device.type == "cuda" else "FP32")
        print(
            f"  Устройство: {gpu_name} | Режим: {mode} | Native NLI Pair + Head Aligned | batch={batch_size}x{grad_accum}",
            flush=True,
        )

    tr_enc = tokenizer(tr_prems, tr_hyps, truncation="only_first", max_length=max_length)
    va_enc = tokenizer(va_prems, va_hyps, truncation="only_first", max_length=max_length)
    te_enc = tokenizer(te_prems, te_hyps, truncation="only_first", max_length=max_length)

    tr_lengths = np.array([len(x) for x in tr_enc["input_ids"]])
    va_order = np.argsort([len(x) for x in va_enc["input_ids"]])
    te_order = np.argsort([len(x) for x in te_enc["input_ids"]])

    class PreTokenizedDataset(Dataset):
        def __init__(self, enc, labels=None, order=None):
            self.enc = enc
            self.labels = labels
            self.order = order

        def __len__(self):
            return len(self.enc["input_ids"])

        def __getitem__(self, idx):
            real_idx = int(self.order[idx]) if self.order is not None else idx
            item = {k: v[real_idx] for k, v in self.enc.items()}
            if self.labels is not None:
                item["labels"] = int(self.labels[real_idx])
            return item

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    tr_ds = PreTokenizedDataset(tr_enc, train_labels)
    va_loader = DataLoader(PreTokenizedDataset(va_enc, order=va_order), batch_size=batch_size * 4, shuffle=False, collate_fn=collator)
    te_loader = DataLoader(PreTokenizedDataset(te_enc, order=te_order), batch_size=batch_size * 4, shuffle=False, collate_fn=collator)

    num_batches_per_epoch = (len(tr_prems) + batch_size - 1) // batch_size
    opt_params = get_grouping_optimizer_params(model, base_lr=lr, head_lr=lr * 3.0, weight_decay=0.01)
    optimizer = torch.optim.AdamW(opt_params)
    total_steps = max(1, (num_batches_per_epoch // grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.02)

    def infer_ordered(loader, order):
        model.eval()
        all_probs = []
        with torch.no_grad():
            for batch in loader:
                b_in = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(**b_in).logits
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs)
        sorted_probs = np.vstack(all_probs)
        unsorted_probs = np.empty_like(sorted_probs)
        unsorted_probs[order] = sorted_probs
        return unsorted_probs

    snap_val_probs = []
    snap_test_probs = []
    snap_f1s = []

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        batch_sampler = make_bucketed_batches(tr_lengths, batch_size, seed=seed * 100 + ep)
        tr_loader = DataLoader(tr_ds, batch_sampler=batch_sampler, collate_fn=collator)

        for step, batch in enumerate(tr_loader):
            labels = batch["labels"].to(device, non_blocking=True)
            b_in = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                outputs = model(**b_in)
                loss = loss_fn(outputs.logits, labels) / grad_accum

            running_loss += loss.item() * grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

        avg_loss = running_loss / max(1, len(tr_loader))
        if ep >= 1 or epochs == 1:
            vp_ep = infer_ordered(va_loader, va_order)
            tp_ep = infer_ordered(te_loader, te_order)
            f1_ep, _ = sol.macro_f1(val_labels, vp_ep.argmax(axis=1))
            print(
                f"  [Fold {fold_idx + 1}/5] Epoch {ep + 1}/{epochs} | loss: {avg_loss:.4f} | val_F1: {f1_ep*100:.2f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )
            snap_val_probs.append(vp_ep)
            snap_test_probs.append(tp_ep)
            snap_f1s.append(f1_ep)
        else:
            print(f"  [Fold {fold_idx + 1}/5] Epoch {ep + 1}/{epochs} | loss: {avg_loss:.4f} | {time.time() - t_ep:.1f}s", flush=True)

    if len(snap_val_probs) == 2:
        # Оптимальный вес между эпохой 2 и эпохой 3 по валидационному F1
        best_w = 1.0 if snap_f1s[1] >= snap_f1s[0] else 0.0
        best_s = max(snap_f1s)
        for w_cand in [0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0]:
            p_cand = (1.0 - w_cand) * snap_val_probs[0] + w_cand * snap_val_probs[1]
            f_cand, _ = sol.macro_f1(val_labels, p_cand.argmax(axis=1))
            if f_cand >= best_s:
                best_s = f_cand
                best_w = w_cand
        val_probs = (1.0 - best_w) * snap_val_probs[0] + best_w * snap_val_probs[1]
        test_probs = (1.0 - best_w) * snap_test_probs[0] + best_w * snap_test_probs[1]
    else:
        val_probs = snap_val_probs[-1]
        test_probs = snap_test_probs[-1]

    del model, optimizer, scheduler, va_loader, te_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val_probs, test_probs


def train_neural_pairwise_sc_verifier(
    model_path: Path,
    train_df,
    test_df,
    y_train,
    folds,
    train_groups,
    test_groups,
    batch_size=4,
    grad_accum=4,
    max_length=384,
):
    """
    Обучает 5-фолдовый нейросетевой бинарный классификатор минимальных пар (S vs C) с TTA (u, v) и (v, u).
    """
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        get_cosine_schedule_with_warmup,
    )

    cand_tr = sol.get_candidate_sc_pairs(train_groups)
    cand_te = sol.get_candidate_sc_pairs(test_groups)

    ckpt_pair = Path("ckpt_pair_sc.npz")
    if ckpt_pair.exists():
        ck = np.load(ckpt_pair, allow_pickle=True)
        oof_p = ck["oof_pair"].item()
        test_p = ck["test_pair"].item()
        print("  Загружен готовый нейросетевой парный верификатор из ckpt_pair_sc.npz!", flush=True)
        return oof_p, test_p

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    def make_pair_text(df, r_u, r_v):
        text = df["text"].iloc[r_u]
        cu = df["claim"].iloc[r_u]
        cv = df["claim"].iloc[r_v]
        du, dv = extract_raw_word_diff(cu, cv)
        hyp = f"Первое утверждение (отличие: «{du}»): {cu} | Второе утверждение (отличие: «{dv}»): {cv}"
        return text, hyp

    te_prems_fwd, te_hyps_fwd = [], []
    te_prems_rev, te_hyps_rev = [], []
    for r_u, r_v, _, _ in cand_te:
        p1, h1 = make_pair_text(test_df, r_u, r_v)
        p2, h2 = make_pair_text(test_df, r_v, r_u)
        te_prems_fwd.append(p1); te_hyps_fwd.append(h1)
        te_prems_rev.append(p2); te_hyps_rev.append(h2)

    te_enc_fwd = tokenizer(te_prems_fwd, te_hyps_fwd, truncation="only_first", max_length=max_length)
    te_enc_rev = tokenizer(te_prems_rev, te_hyps_rev, truncation="only_first", max_length=max_length)

    class PairDS(Dataset):
        def __init__(self, enc, labels=None):
            self.enc = enc
            self.labels = labels

        def __len__(self):
            return len(self.enc["input_ids"])

        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.enc.items()}
            if self.labels is not None:
                item["labels"] = int(self.labels[idx])
            return item

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    te_loader_fwd = DataLoader(PairDS(te_enc_fwd), batch_size=batch_size * 4, shuffle=False, collate_fn=collator)
    te_loader_rev = DataLoader(PairDS(te_enc_rev), batch_size=batch_size * 4, shuffle=False, collate_fn=collator)

    oof_pair_probs = {}
    test_pair_accum = np.zeros(len(cand_te), dtype=np.float64)

    for f in range(5):
        t_f = time.time()
        tr_p, tr_h, tr_y = [], [], []
        va_pairs = []
        va_p_fwd, va_h_fwd, va_p_rev, va_h_rev = [], [], [], []

        for r_u, r_v, _, _ in cand_tr:
            if folds[r_u] != f:
                if {y_train[r_u], y_train[r_v]} == {0, 2}:
                    lbl = 1 if y_train[r_u] == 2 else 0
                    p1, h1 = make_pair_text(train_df, r_u, r_v)
                    p2, h2 = make_pair_text(train_df, r_v, r_u)
                    tr_p.append(p1); tr_h.append(h1); tr_y.append(lbl)
                    tr_p.append(p2); tr_h.append(h2); tr_y.append(1 - lbl)
            else:
                va_pairs.append((r_u, r_v))
                p1, h1 = make_pair_text(train_df, r_u, r_v)
                p2, h2 = make_pair_text(train_df, r_v, r_u)
                va_p_fwd.append(p1); va_h_fwd.append(h1)
                va_p_rev.append(p2); va_h_rev.append(h2)

        tr_enc = tokenizer(tr_p, tr_h, truncation="only_first", max_length=max_length)
        va_enc_fwd = tokenizer(va_p_fwd, va_h_fwd, truncation="only_first", max_length=max_length)
        va_enc_rev = tokenizer(va_p_rev, va_h_rev, truncation="only_first", max_length=max_length)

        tr_lengths = np.array([len(x) for x in tr_enc["input_ids"]])
        tr_ds = PairDS(tr_enc, tr_y)
        va_loader_fwd = DataLoader(PairDS(va_enc_fwd), batch_size=batch_size * 4, shuffle=False, collate_fn=collator)
        va_loader_rev = DataLoader(PairDS(va_enc_rev), batch_size=batch_size * 4, shuffle=False, collate_fn=collator)

        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path), num_labels=2, ignore_mismatched_sizes=True, local_files_only=True
        ).float().to(device)

        epochs = 2
        num_batches = (len(tr_p) + batch_size - 1) // batch_size
        opt_params = get_grouping_optimizer_params(model, base_lr=2e-5, head_lr=8e-5, weight_decay=0.01)
        optimizer = torch.optim.AdamW(opt_params)
        total_steps = max(1, (num_batches // grad_accum) * epochs)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.02)

        for ep in range(epochs):
            model.train()
            optimizer.zero_grad()
            bsamp = make_bucketed_batches(tr_lengths, batch_size, seed=700 + f * 10 + ep)
            tr_loader = DataLoader(tr_ds, batch_sampler=bsamp, collate_fn=collator)
            for step, batch in enumerate(tr_loader):
                labels = batch["labels"].to(device, non_blocking=True)
                b_in = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(**b_in).logits
                    loss = loss_fn(logits, labels) / grad_accum
                loss.backward()
                if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

        def infer_p1(loader):
            model.eval()
            out = []
            with torch.no_grad():
                for batch in loader:
                    b_in = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits = model(**b_in).logits
                        p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                    out.append(p)
            return np.concatenate(out)

        vp_f = infer_p1(va_loader_fwd)
        vp_r = infer_p1(va_loader_rev)
        vp_sym = 0.5 * (vp_f + (1.0 - vp_r))

        correct, total_sc = 0, 0
        for idx_p, (r_u, r_v) in enumerate(va_pairs):
            p_val = float(vp_sym[idx_p])
            oof_pair_probs[(r_u, r_v)] = p_val
            oof_pair_probs[(r_v, r_u)] = 1.0 - p_val
            if {y_train[r_u], y_train[r_v]} == {0, 2}:
                total_sc += 1
                if (p_val > 0.5 and y_train[r_u] == 2) or (p_val <= 0.5 and y_train[r_v] == 2):
                    correct += 1

        tp_f = infer_p1(te_loader_fwd)
        tp_r = infer_p1(te_loader_rev)
        test_pair_accum += 0.5 * (tp_f + (1.0 - tp_r)) / 5.0

        acc_sc = (100.0 * correct / max(1, total_sc))
        print(f"  [PairVerifier Fold {f + 1}/5] Точность выбора S против C: {acc_sc:.2f}% | {time.time() - t_f:.1f}s", flush=True)

        del model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    test_pair_probs = {}
    for idx_p, (r_u, r_v, _, _) in enumerate(cand_te):
        p_val = float(test_pair_accum[idx_p])
        test_pair_probs[(r_u, r_v)] = p_val
        test_pair_probs[(r_v, r_u)] = 1.0 - p_val

    np.savez(ckpt_pair, oof_pair=oof_pair_probs, test_pair=test_pair_probs)
    return oof_pair_probs, test_pair_probs


# ==============================================================================
# GRANDMASTER META-STACKER, SINKHORN FAMILY NORMALIZATION & 3^n DECODER
# ==============================================================================

def find_optimal_trans_weights(oof_t_mat, y_train):
    """Автоматически находит оптимальные веса смешивания трансформерных моделей на OOF."""
    n_models = oof_t_mat.shape[1] // 3
    if n_models == 1:
        return [1.0]

    indiv_f1s = []
    for m in range(n_models):
        p_m = oof_t_mat[:, 3 * m : 3 * (m + 1)]
        f1_m, _ = sol.macro_f1(y_train, p_m.argmax(axis=1))
        indiv_f1s.append(f1_m)
    print(f"  Raw OOF Macro-F1 отдельных трансформеров: {[round(x * 100, 2) for x in indiv_f1s]}", flush=True)

    rng = np.random.RandomState(42)
    best_w = np.zeros(n_models)
    best_w[int(np.argmax(indiv_f1s))] = 1.0
    best_f1 = max(indiv_f1s)

    # Перебор кандидатных весов на симплексе с акцентом на сильнейшие модели
    candidates = [best_w.copy()]
    base_prior = np.array([max(1e-4, f - 0.85) ** 3 for f in indiv_f1s])
    base_prior /= np.sum(base_prior)
    candidates.append(base_prior)

    for _ in range(300):
        w = rng.dirichlet(np.ones(n_models))
        candidates.append(w)
        w2 = rng.dirichlet(1.0 + 8.0 * base_prior)
        candidates.append(w2)

    for w in candidates:
        blend = sum(w[m] * oof_t_mat[:, 3 * m : 3 * (m + 1)] for m in range(n_models))
        f1_c, _ = sol.macro_f1(y_train, blend.argmax(axis=1))
        if f1_c > best_f1:
            best_f1 = f1_c
            best_w = w

    print(f"  Оптимальные веса трансформеров: {[round(float(x), 3) for x in best_w]} -> Raw Blend F1: {best_f1*100:.2f}", flush=True)
    return best_w.tolist()


def build_trans_family_features(oof_t_mat, post_groups, weights):
    """
    Строит семейно-относительные признаки и бистохастическую нормализацию Синкхорна
    по вероятностям всех трансформерных моделей внутри каждого семейства и поста.
    """
    n_rows, n_cols = oof_t_mat.shape
    n_models = n_cols // 3
    w_sum = sum(weights)
    t_ens = sum((weights[m] / w_sum) * oof_t_mat[:, 3 * m : 3 * (m + 1)] for m in range(n_models))

    log_t_ens = np.log(np.clip(t_ens, 1e-7, 1.0))
    log_t_all = np.log(np.clip(oof_t_mat, 1e-7, 1.0))

    feats = [None] * n_rows
    for idxs, clusters, sim_mat in post_groups:
        post_t = np.array([t_ens[r] for r in idxs])
        post_mean_t = np.mean(post_t, axis=0)
        post_max_t = np.max(post_t, axis=0)
        post_sum_t = np.sum(post_t, axis=0)

        for cl in clusters:
            k = len(cl)
            fam_t = np.array([t_ens[idxs[x]] for x in cl])
            fam_mean_t = np.mean(fam_t, axis=0)
            fam_max_t = np.max(fam_t, axis=0)
            fam_sum_t = np.sum(fam_t, axis=0) + 1e-7

            sk = fam_t.copy() + 1e-6
            for _ in range(6):
                sk /= np.sum(sk, axis=0, keepdims=True) / (k / 3.0)
                sk /= np.sum(sk, axis=1, keepdims=True)

            triplet_best_pair = None
            triplet_third = None
            hub_node = None
            if k == 3:
                p_list = sorted([(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)], reverse=True)
                triplet_best_pair = {p_list[0][1], p_list[0][2]}
                triplet_third = [x for x in cl if x not in triplet_best_pair][0]
                sums = sorted([(sum(sim_mat[a, b] for b in cl if b != a), a) for a in cl], reverse=True)
                hub_node = sums[0][1]

            for local_idx, i in enumerate(cl):
                r_i = idxs[i]
                other_members = [j for j in cl if j != i]
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    r_j = idxs[j_star]
                    sib_t = t_ens[r_j]
                    sib_log_t = log_t_ens[r_j]
                    sib_all = oof_t_mat[r_j]
                    sib_log_all = log_t_all[r_j]
                else:
                    sib_t = np.zeros(3); sib_log_t = np.zeros(3)
                    sib_all = np.zeros(n_cols); sib_log_all = np.zeros(n_cols)

                if k == 3 and i in triplet_best_pair and triplet_third is not None:
                    third_t = t_ens[idxs[triplet_third]]
                    third_log_t = log_t_ens[idxs[triplet_third]]
                elif k == 3 and i == triplet_third:
                    pair_idxs = [idxs[x] for x in triplet_best_pair]
                    third_t = np.mean([t_ens[px] for px in pair_idxs], axis=0)
                    third_log_t = np.mean([log_t_ens[px] for px in pair_idxs], axis=0)
                else:
                    third_t = np.zeros(3); third_log_t = np.zeros(3)

                is_hub = 1.0 if (k == 3 and i == hub_node) else 0.0
                feats[r_i] = np.concatenate([
                    oof_t_mat[r_i],
                    log_t_all[r_i],
                    oof_t_mat[r_i] - sib_all,
                    log_t_all[r_i] - sib_log_all,
                    t_ens[r_i],
                    log_t_ens[r_i],
                    sk[local_idx],
                    t_ens[r_i] / fam_sum_t,
                    sib_t,
                    t_ens[r_i] - sib_t,
                    log_t_ens[r_i] - sib_log_t,
                    third_t,
                    t_ens[r_i] - third_t,
                    log_t_ens[r_i] - third_log_t,
                    t_ens[r_i] - fam_mean_t,
                    t_ens[r_i] - fam_max_t,
                    t_ens[r_i] - post_mean_t,
                    t_ens[r_i] - post_max_t,
                    post_sum_t,
                    [is_hub],
                ])
    return np.array(feats, dtype=np.float64), t_ens


def decode_post_groups_gm(
    probs,
    pair_probs,
    post_groups,
    X_f,
    fam2_minpair_dup_pen=5.0,
    fam2_other_sc_dup_pen=4.0,
    fam2_other_nn_dup_pen=0.6,
    fam2_nonmin_sc_pen=1.2,
    fam3_dup_pen=4.5,
    hub_n_pen=1.5,
    third_s_pen=1.0,
    post_cap2_pen=8.0,
    pair_weight=0.35,
    post5_min1_pen=2.5,
    class_bias=(0.0, 0.0, 0.0),
):
    preds = np.zeros(len(probs), dtype=int)
    log_p = np.log(np.clip(probs, 1e-7, 1.0)) + np.array(class_bias).reshape(1, 3)

    for idxs, clusters, sim_mat in post_groups:
        n = len(idxs)
        if n == 1:
            preds[idxs[0]] = int(np.argmax(log_p[idxs[0]]))
            continue

        grids = np.meshgrid(*([[0, 1, 2]] * n), indexing="ij")
        assigns = np.stack([g.ravel() for g in grids], axis=1)
        scores = np.zeros(assigns.shape[0], dtype=np.float64)

        for i in range(n):
            scores += log_p[idxs[i], assigns[:, i]]

        for cl in clusters:
            if len(cl) == 2:
                u, v = cl[0], cl[1]
                r_u, r_v = idxs[u], idxs[v]
                same_mask = (assigns[:, u] == assigns[:, v])
                same_sc = same_mask & ((assigns[:, u] == 0) | (assigns[:, u] == 2))
                same_nn = same_mask & (assigns[:, u] == 1)

                if X_f[r_u, 57] > 0.5:
                    scores[same_sc] -= fam2_minpair_dup_pen * 1.5
                    scores[same_nn] -= fam2_minpair_dup_pen * 0.9
                else:
                    scores[same_sc] -= fam2_other_sc_dup_pen
                    scores[same_nn] -= fam2_other_nn_dup_pen
                    both_sc = ((assigns[:, u] == 0) & (assigns[:, v] == 2)) | ((assigns[:, u] == 2) & (assigns[:, v] == 0))
                    scores[both_sc] -= fam2_nonmin_sc_pen

                if (r_u, r_v) in pair_probs and pair_weight > 0:
                    p_u_S = np.clip(pair_probs[(r_u, r_v)], 1e-5, 1.0 - 1e-5)
                    mask_uS_vC = (assigns[:, u] == 2) & (assigns[:, v] == 0)
                    mask_uC_vS = (assigns[:, u] == 0) & (assigns[:, v] == 2)
                    scores[mask_uS_vC] += pair_weight * np.log(p_u_S / 0.5)
                    scores[mask_uC_vS] += pair_weight * np.log((1.0 - p_u_S) / 0.5)

            elif len(cl) == 3:
                u, v, w = cl[0], cl[1], cl[2]
                dup_uv = (assigns[:, u] == assigns[:, v])
                dup_uw = (assigns[:, u] == assigns[:, w])
                dup_vw = (assigns[:, v] == assigns[:, w])
                n_dups = dup_uv.astype(int) + dup_uw.astype(int) + dup_vw.astype(int)
                scores -= fam3_dup_pen * n_dups

                p_list = sorted([(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)], reverse=True)
                _, a_best, b_best = p_list[0]
                c_third = [x for x in cl if x not in (a_best, b_best)][0]

                sums = sorted([(sum(sim_mat[a, b] for b in cl if b != a), a) for a in cl], reverse=True)
                hub = sums[0][1]

                if hub_n_pen > 0:
                    scores[assigns[:, hub] == 1] -= hub_n_pen
                if third_s_pen > 0:
                    scores[assigns[:, c_third] == 2] -= third_s_pen

                r_a, r_b = idxs[a_best], idxs[b_best]
                if (r_a, r_b) in pair_probs and pair_weight > 0:
                    p_a_S = np.clip(pair_probs[(r_a, r_b)], 1e-5, 1.0 - 1e-5)
                    mask_aS_bC = (assigns[:, a_best] == 2) & (assigns[:, b_best] == 0)
                    mask_aC_bS = (assigns[:, a_best] == 0) & (assigns[:, b_best] == 2)
                    scores[mask_aS_bC] += pair_weight * np.log(p_a_S / 0.5)
                    scores[mask_aC_bS] += pair_weight * np.log((1.0 - p_a_S) / 0.5)

        for c in range(3):
            cnt_c = np.sum(assigns == c, axis=1)
            over_mask = (cnt_c > 2)
            scores[over_mask] -= post_cap2_pen * (cnt_c[over_mask] - 2)
            if n >= 5:
                zero_mask = (cnt_c == 0)
                scores[zero_mask] -= post5_min1_pen

        best_a = assigns[np.argmax(scores)]
        for i in range(n):
            preds[idxs[i]] = best_a[i]

    return preds


def build_cpu_base_bundle(train, test, y_train, folds):
    """Вычисляет все структурные признаки v3/v5/v6 и 3-view TF-IDF признаки из solution.py."""
    X_tr_v3, addon_tr, train_groups, unm_tr, diff_tr, cnorm_tr = sol.extract_all_features(train)
    X_te_v3, addon_te, test_groups, unm_te, diff_te, cnorm_te = sol.extract_all_features(test)
    addon_tr_v6 = sol.extract_addon_v6(train, train_groups)
    addon_te_v6 = sol.extract_addon_v6(test, test_groups)

    oof_tfidf = np.zeros((len(train), 9), dtype=np.float64)
    test_tfidf = np.zeros((len(test), 9), dtype=np.float64)
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        v1_char = sol.FastTfidfVectorizer(mode="char_wb", ngram_range=(2, 5), min_df=3, max_features=20000).fit(train["claim"].iloc[tr_idx])
        v1_word = sol.FastTfidfVectorizer(mode="word", ngram_range=(1, 2), min_df=2, max_features=15000).fit([cnorm_tr[i] for i in tr_idx])
        X_tr_1 = sparse.hstack([v1_char.transform(train["claim"].iloc[tr_idx]), v1_word.transform([cnorm_tr[i] for i in tr_idx])]).tocsr()
        X_va_1 = sparse.hstack([v1_char.transform(train["claim"].iloc[va_idx]), v1_word.transform([cnorm_tr[i] for i in va_idx])]).tocsr()
        X_te_1 = sparse.hstack([v1_char.transform(test["claim"]), v1_word.transform(cnorm_te)]).tocsr()
        W1 = sol.fit_sparse_logreg(X_tr_1, y_train[tr_idx], C=0.8)
        oof_tfidf[va_idx, 0:3] = sol.predict_sparse_logreg(X_va_1, W1)
        test_tfidf[:, 0:3] += sol.predict_sparse_logreg(X_te_1, W1) / 5.0

        v2_word = sol.FastTfidfVectorizer(mode="word", ngram_range=(1, 2), min_df=2, max_features=10000).fit([unm_tr[i] for i in tr_idx])
        v2_char = sol.FastTfidfVectorizer(mode="char_wb", ngram_range=(3, 5), min_df=3, max_features=10000).fit([unm_tr[i] for i in tr_idx])
        X_tr_2 = sparse.hstack([v2_word.transform([unm_tr[i] for i in tr_idx]), v2_char.transform([unm_tr[i] for i in tr_idx])]).tocsr()
        X_va_2 = sparse.hstack([v2_word.transform([unm_tr[i] for i in va_idx]), v2_char.transform([unm_tr[i] for i in va_idx])]).tocsr()
        X_te_2 = sparse.hstack([v2_word.transform(unm_te), v2_char.transform(unm_te)]).tocsr()
        W2 = sol.fit_sparse_logreg(X_tr_2, y_train[tr_idx], C=0.5)
        oof_tfidf[va_idx, 3:6] = sol.predict_sparse_logreg(X_va_2, W2)
        test_tfidf[:, 3:6] += sol.predict_sparse_logreg(X_te_2, W2) / 5.0

        v3_word = sol.FastTfidfVectorizer(mode="word", ngram_range=(1, 2), min_df=2, max_features=8000).fit([diff_tr[i] for i in tr_idx])
        v3_char = sol.FastTfidfVectorizer(mode="char_wb", ngram_range=(2, 5), min_df=2, max_features=8000).fit([diff_tr[i] for i in tr_idx])
        X_tr_3 = sparse.hstack([v3_word.transform([diff_tr[i] for i in tr_idx]), v3_char.transform([diff_tr[i] for i in tr_idx])]).tocsr()
        X_va_3 = sparse.hstack([v3_word.transform([diff_tr[i] for i in va_idx]), v3_char.transform([diff_tr[i] for i in va_idx])]).tocsr()
        X_te_3 = sparse.hstack([v3_word.transform(diff_te), v3_char.transform(diff_te)]).tocsr()
        W3 = sol.fit_sparse_logreg(X_tr_3, y_train[tr_idx], C=0.5)
        oof_tfidf[va_idx, 6:9] = sol.predict_sparse_logreg(X_va_3, W3)
        test_tfidf[:, 6:9] += sol.predict_sparse_logreg(X_te_3, W3) / 5.0

    X_full_tr = sol.add_group_tfidf_features(X_tr_v3, oof_tfidf, train_groups)
    X_full_te = sol.add_group_tfidf_features(X_te_v3, test_tfidf, test_groups)
    X_cpu_tr = np.hstack([X_full_tr, addon_tr, addon_tr_v6])
    X_cpu_te = np.hstack([X_full_te, addon_te, addon_te_v6])
    return X_tr_v3, addon_tr_v6, X_cpu_tr, X_cpu_te, train_groups, test_groups


def run_grandmaster_stacker_and_decoder(
    X_cpu_tr,
    X_cpu_te,
    oof_t_mat,
    test_t_mat,
    y_train,
    folds,
    train_groups,
    test_groups,
    test_df,
    out_csv,
    neural_oof_pair=None,
    neural_test_pair=None,
):
    opt_weights = find_optimal_trans_weights(oof_t_mat, y_train)
    t_fam_tr, t_ens_tr = build_trans_family_features(oof_t_mat, train_groups, opt_weights)
    t_fam_te, t_ens_te = build_trans_family_features(test_t_mat, test_groups, opt_weights)

    cand_tr = sol.get_candidate_sc_pairs(train_groups)
    cand_te = sol.get_candidate_sc_pairs(test_groups)

    def pair_feat_gm(r_u, r_v, X_c, t_mat, t_e, n_pair_dict):
        duv = np.clip(X_c[r_u] - X_c[r_v], -15.0, 15.0)
        n_m = t_mat.shape[1] // 3
        t_los = []
        for m in range(n_m):
            p_m = t_mat[:, 3 * m : 3 * (m + 1)]
            lo = (np.log(np.clip(p_m[r_u, 2], 1e-7, 1.0)) - np.log(np.clip(p_m[r_u, 0], 1e-7, 1.0))) - (
                np.log(np.clip(p_m[r_v, 2], 1e-7, 1.0)) - np.log(np.clip(p_m[r_v, 0], 1e-7, 1.0))
            )
            t_los.append(lo)
        ens_lo = (np.log(np.clip(t_e[r_u, 2], 1e-7, 1.0)) - np.log(np.clip(t_e[r_u, 0], 1e-7, 1.0))) - (
            np.log(np.clip(t_e[r_v, 2], 1e-7, 1.0)) - np.log(np.clip(t_e[r_v, 0], 1e-7, 1.0))
        )
        t_los.append(ens_lo)
        if n_pair_dict is not None and (r_u, r_v) in n_pair_dict:
            np_uv = np.clip(n_pair_dict[(r_u, r_v)], 1e-5, 1.0 - 1e-5)
            t_los.append(np.log(np_uv / (1.0 - np_uv)))
        return np.concatenate([t_los, duv])

    oof_pair = {}
    test_pair = {(r_u, r_v): 0.0 for r_u, r_v, _, _ in cand_te}

    for f in range(5):
        X_p, y_p = [], []
        va_p = []
        for r_u, r_v, _, _ in cand_tr:
            if folds[r_u] != f:
                if {y_train[r_u], y_train[r_v]} == {0, 2}:
                    ft = pair_feat_gm(r_u, r_v, X_cpu_tr, oof_t_mat, t_ens_tr, neural_oof_pair)
                    lbl = 1.0 if y_train[r_u] == 2 else 0.0
                    X_p.append(ft); y_p.append(lbl)
                    X_p.append(-ft); y_p.append(1.0 - lbl)
            else:
                va_p.append((r_u, r_v))
        X_p = np.array(X_p)
        y_p = np.array(y_p)
        std_p = np.std(X_p, axis=0, keepdims=True) + 1e-5
        X_p_norm = X_p / std_p

        w_p = np.zeros(X_p.shape[1])
        for C_v in [0.02, 0.06, 0.15]:
            w_p += sol.fit_antisym_binary(X_p_norm, y_p, C=C_v) / 3.0

        for r_u, r_v in va_p:
            ft = pair_feat_gm(r_u, r_v, X_cpu_tr, oof_t_mat, t_ens_tr, neural_oof_pair) / std_p.ravel()
            p_u_S = float(expit(np.dot(ft, w_p)))
            if neural_oof_pair is not None and (r_u, r_v) in neural_oof_pair:
                p_u_S = 0.50 * p_u_S + 0.50 * float(neural_oof_pair[(r_u, r_v)])
            oof_pair[(r_u, r_v)] = p_u_S
            oof_pair[(r_v, r_u)] = 1.0 - p_u_S

        for r_u, r_v, _, _ in cand_te:
            ft_te = pair_feat_gm(r_u, r_v, X_cpu_te, test_t_mat, t_ens_te, neural_test_pair) / std_p.ravel()
            p_u_S_te = float(expit(np.dot(ft_te, w_p)))
            if neural_test_pair is not None and (r_u, r_v) in neural_test_pair:
                p_u_S_te = 0.50 * p_u_S_te + 0.50 * float(neural_test_pair[(r_u, r_v)])
            test_pair[(r_u, r_v)] += p_u_S_te / 5.0

    for r_u, r_v, _, _ in cand_te:
        test_pair[(r_v, r_u)] = 1.0 - test_pair[(r_u, r_v)]

    def attach_pair_col(n_rows, groups, p_dict):
        col = np.full((n_rows, 2), 0.0, dtype=np.float64)
        for idxs, clusters, sim_mat in groups:
            for cl in clusters:
                k = len(cl)
                if k >= 2:
                    p_list = sorted([(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)], reverse=True)
                    _, a_b, b_b = p_list[0]
                    ra, rb = idxs[a_b], idxs[b_b]
                    pa = p_dict.get((ra, rb), 0.5)
                    col[ra] = [pa - 0.5, np.log(np.clip(pa, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - pa, 1e-5, 1.0 - 1e-5))]
                    col[rb] = [0.5 - pa, -col[ra, 1]]
        return col

    pcol_tr = attach_pair_col(len(y_train), train_groups, oof_pair)
    pcol_te = attach_pair_col(len(test_df), test_groups, test_pair)

    X_meta_tr = np.hstack([np.ones((len(y_train), 1)), t_fam_tr, pcol_tr, X_cpu_tr])
    X_meta_te = np.hstack([np.ones((len(test_df), 1)), t_fam_te, pcol_te, X_cpu_te])

    oof_lr = np.zeros((len(y_train), 3)); test_lr = np.zeros((len(test_df), 3))
    oof_mlp = np.zeros((len(y_train), 3)); test_mlp = np.zeros((len(test_df), 3))
    oof_gbt = np.zeros((len(y_train), 3)); test_gbt = np.zeros((len(test_df), 3))

    gbt_specs = [
        (140, 0.05, 4, 20, 10.0, 0.80, 0.70, 42),
        (140, 0.045, 5, 25, 14.0, 0.80, 0.65, 142),
        (160, 0.055, 3, 16, 8.0, 0.85, 0.75, 242),
        (130, 0.05, 4, 18, 12.0, 0.75, 0.70, 342),
    ]

    for f in range(5):
        tr_m = (folds != f)
        va_m = (folds == f)
        X_tr_clip = np.clip(X_meta_tr[tr_m], -20.0, 25.0)
        X_va_clip = np.clip(X_meta_tr[va_m], -20.0, 25.0)
        X_te_clip = np.clip(X_meta_te, -20.0, 25.0)

        mm = np.mean(X_tr_clip[:, 1:], axis=0, keepdims=True)
        sm = np.std(X_tr_clip[:, 1:], axis=0, keepdims=True) + 1e-5
        X_tr_s = X_tr_clip.copy(); X_tr_s[:, 1:] = (X_tr_s[:, 1:] - mm) / sm
        X_va_s = X_va_clip.copy(); X_va_s[:, 1:] = (X_va_s[:, 1:] - mm) / sm
        X_te_s = X_te_clip.copy(); X_te_s[:, 1:] = (X_te_s[:, 1:] - mm) / sm

        for C_val in [0.03, 0.08, 0.20]:
            W_m = sol.fit_logreg(X_tr_s, y_train[tr_m], C=C_val, maxiter=140)
            oof_lr[va_m] += softmax(X_va_s @ W_m, axis=1) / 3.0
            test_lr += softmax(X_te_s @ W_m, axis=1) / 15.0

        for sd, nh, reg in [(42, 48, 10.0), (101, 32, 8.0), (202, 64, 14.0)]:
            prm = sol.fit_mlp(X_tr_s[:, 1:], y_train[tr_m], n_hidden=nh, l2_reg=reg, seed=sd + f, maxiter=100)
            oof_mlp[va_m] += sol.predict_proba_mlp(X_va_s[:, 1:], prm) / 3.0
            test_mlp += sol.predict_proba_mlp(X_te_s[:, 1:], prm) / 15.0

        for ne, lr_g, md, msl, l2r, sub_s, col_s, sd in gbt_specs:
            gm = sol.UltraFastHistGBT(
                n_estimators=ne, learning_rate=lr_g, max_depth=md,
                min_samples_leaf=msl, l2_reg=l2r, subsample=sub_s, colsample=col_s, seed=sd + f
            ).fit(X_meta_tr[tr_m, 1:], y_train[tr_m])
            oof_gbt[va_m] += gm.predict_proba(X_meta_tr[va_m, 1:]) / len(gbt_specs)
            test_gbt += gm.predict_proba(X_meta_te[:, 1:]) / (5.0 * len(gbt_specs))

    best_f1 = -1.0
    best_cfg = None
    for w_trans in [0.20, 0.35, 0.50, 0.65]:
        for w_gbt in [0.15, 0.25, 0.35]:
            w_rem = max(0.0, 1.0 - w_trans - w_gbt)
            w_lr = 0.55 * w_rem
            w_mlp = 0.45 * w_rem
            blend_oof = w_trans * t_ens_tr + w_gbt * oof_gbt + w_lr * oof_lr + w_mlp * oof_mlp
            for f3_pen in [2.5, 4.0, 5.5]:
                for f2_pen in [2.0, 4.0, 5.5]:
                    for pw in [0.10, 0.25, 0.45]:
                        for hn_pen, ts_pen in [(0.0, 0.0), (1.2, 0.8), (2.2, 1.4)]:
                            preds = decode_post_groups_gm(
                                blend_oof, oof_pair, train_groups, X_cpu_tr,
                                fam2_minpair_dup_pen=f2_pen, fam2_other_sc_dup_pen=f2_pen,
                                fam2_other_nn_dup_pen=0.5, fam2_nonmin_sc_pen=0.8 if hn_pen > 0 else 0.0,
                                fam3_dup_pen=f3_pen, hub_n_pen=hn_pen, third_s_pen=ts_pen,
                                post_cap2_pen=8.0, pair_weight=pw, post5_min1_pen=2.0
                            )
                            f1_v, f1s_v = sol.macro_f1(y_train, preds)
                            if f1_v > best_f1:
                                best_f1 = f1_v
                                best_cfg = (w_trans, w_gbt, w_lr, w_mlp, f3_pen, f2_pen, pw, hn_pen, ts_pen, f1s_v)

    w_trans, w_gbt, w_lr, w_mlp, f3_pen, f2_pen, pw, hn_pen, ts_pen, best_f1s = best_cfg
    blend_oof = w_trans * t_ens_tr + w_gbt * oof_gbt + w_lr * oof_lr + w_mlp * oof_mlp
    blend_test = w_trans * t_ens_te + w_gbt * test_gbt + w_lr * test_lr + w_mlp * test_mlp

    best_bias = [0.0, 0.0, 0.0]
    for c_idx in range(3):
        for delta in [-0.20, -0.10, -0.05, 0.05, 0.10, 0.20]:
            cand_bias = list(best_bias)
            cand_bias[c_idx] += delta
            preds = decode_post_groups_gm(
                blend_oof, oof_pair, train_groups, X_cpu_tr,
                fam2_minpair_dup_pen=f2_pen, fam2_other_sc_dup_pen=f2_pen,
                fam2_other_nn_dup_pen=0.5, fam2_nonmin_sc_pen=0.8 if hn_pen > 0 else 0.0,
                fam3_dup_pen=f3_pen, hub_n_pen=hn_pen, third_s_pen=ts_pen,
                post_cap2_pen=8.0, pair_weight=pw, post5_min1_pen=2.0,
                class_bias=tuple(cand_bias)
            )
            f1_v, f1s_v = sol.macro_f1(y_train, preds)
            if f1_v > best_f1 + 1e-5:
                best_f1 = f1_v
                best_f1s = f1s_v
                best_bias = cand_bias

    print(
        f"  -> ИТОГОВЫЙ OOF Macro-F1 ({out_csv}): {best_f1*100:.2f} | по классам: {[round(float(x)*100, 2) for x in best_f1s]}",
        flush=True,
    )

    test_dec = decode_post_groups_gm(
        blend_test, test_pair, test_groups, X_cpu_te,
        fam2_minpair_dup_pen=f2_pen, fam2_other_sc_dup_pen=f2_pen,
        fam2_other_nn_dup_pen=0.5, fam2_nonmin_sc_pen=0.8 if hn_pen > 0 else 0.0,
        fam3_dup_pen=f3_pen, hub_n_pen=hn_pen, third_s_pen=ts_pen,
        post_cap2_pen=8.0, pair_weight=pw, post5_min1_pen=2.0,
        class_bias=tuple(best_bias)
    )
    sub = pd.DataFrame({"id": test_df["id"], "label": [sol.ID2LABEL[i] for i in test_dec]})
    sub.to_csv(out_csv, index=False)
    print(f"  -> Сохранен файл {out_csv}! Распределение классов: { {k: int(v) for k, v in sub['label'].value_counts().items()} }", flush=True)


def main():
    prevent_windows_sleep()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--model_dir", type=str, default="./models_cache")
    parser.add_argument("--download_only", action="store_true")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    args = parser.parse_args()

    model_names = [
        "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "cointegrated/rubert-base-cased-nli-threeway",
    ]
    model_dir = Path(args.model_dir)

    if args.download_only:
        download_pretrained_models(model_dir, model_names)
        return

    t0 = time.time()
    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.csv" if (data_dir / "train.csv").exists() else sol.find_data_files()[0]
    test_path = data_dir / "test.csv" if (data_dir / "test.csv").exists() else sol.find_data_files()[1]

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y_train = np.array([sol.LABEL2ID[l] for l in train["label"]])

    unique_texts = train["text"].unique()
    rng = np.random.RandomState(sol.SEED)
    shuffled_texts = unique_texts.copy()
    rng.shuffle(shuffled_texts)
    text2fold = {t: i % 5 for i, t in enumerate(shuffled_texts)}
    folds = np.array([text2fold[t] for t in train["text"]])

    print("1. Извлечение полных структурных признаков (v3/v5/v6) и 3-view TF-IDF...", flush=True)
    X_tr_v3, addon_tr_v6, X_cpu_tr, X_cpu_te, train_groups, test_groups = build_cpu_base_bundle(train, test, y_train, folds)

    v1_ckpt_path = Path("ckpt_trans_cache.npz")
    oof_v1, test_v1 = None, None
    if v1_ckpt_path.exists():
        ck1 = np.load(v1_ckpt_path)
        if ck1["done_mask"].all():
            oof_v1 = ck1["oof_trans"]
            test_v1 = ck1["test_trans"]

    tr_prems, tr_hyps = prepare_nli_pairs_v3(train, train_groups, X_tr_v3, addon_tr_v6)
    te_prems, te_hyps = prepare_nli_pairs_v3(test, test_groups, X_cpu_te[:, :X_tr_v3.shape[1]], X_cpu_te[:, -20:])

    v3_ckpt_path = Path("ckpt_trans_v3.npz")
    if v3_ckpt_path.exists():
        ck3 = np.load(v3_ckpt_path)
        oof_v3 = ck3["oof_trans"]
        test_v3 = ck3["test_trans"]
        done_v3 = ck3["done_mask"]
        print(f"Загружен чекпоинт {v3_ckpt_path}: готово фолдов {int(done_v3.sum())}/{done_v3.size}", flush=True)
    else:
        oof_v3 = np.zeros((len(train), 3 * len(model_names)), dtype=np.float64)
        test_v3 = np.zeros((len(test), 3 * len(model_names)), dtype=np.float64)
        done_v3 = np.zeros((len(model_names), 5), dtype=bool)

    for m_idx, name in enumerate(model_names):
        m_path = model_dir / name.replace("/", "__")
        if not m_path.exists():
            raise FileNotFoundError(f"Модель {m_path} не найдена! Сначала запустите с флагом --download_only.")
        print(f"\n[Фаза 2.{m_idx+1}] 5-фолдовое дообучение NLI-трансформера v3 (Head-Aligned + Diff Pairs): {name}...", flush=True)
        for f in range(5):
            if done_v3[m_idx, f]:
                print(f"  [Fold {f + 1}/5] Пропуск (уже сохранено в ckpt_trans_v3.npz)", flush=True)
                continue
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            vp, tp = train_and_predict_nli_pair_fold(
                m_path,
                [tr_prems[i] for i in tr_idx],
                [tr_hyps[i] for i in tr_idx],
                y_train[tr_idx],
                [tr_prems[i] for i in va_idx],
                [tr_hyps[i] for i in va_idx],
                y_train[va_idx],
                te_prems,
                te_hyps,
                fold_idx=f,
                epochs=3,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                seed=sol.SEED + 50 + f,
            )
            oof_v3[va_idx, m_idx * 3 : (m_idx + 1) * 3] = vp
            test_v3[:, m_idx * 3 : (m_idx + 1) * 3] += tp / 5.0
            done_v3[m_idx, f] = True
            np.savez(v3_ckpt_path, oof_trans=oof_v3, test_trans=test_v3, done_mask=done_v3)

            f1_fold, _ = sol.macro_f1(y_train[va_idx], vp.argmax(axis=1))
            print(f"  [Fold {f + 1}/5] Snapshot-Blended Val Macro-F1: {f1_fold * 100:.2f} (сохранено в ckpt_trans_v3.npz)", flush=True)

        if m_idx == 0:
            print("Сохранение промежуточного сабмита после mDeBERTa-v3 (v3)...", flush=True)
            comb_oof = np.hstack([oof_v3[:, 0:3], oof_v1]) if oof_v1 is not None else oof_v3[:, 0:3]
            comb_test = np.hstack([test_v3[:, 0:3], test_v1]) if test_v1 is not None else test_v3[:, 0:3]
            run_grandmaster_stacker_and_decoder(
                X_cpu_tr, X_cpu_te, comb_oof, comb_test,
                y_train, folds, train_groups, test_groups, test,
                "submission_mdeberta_v3.csv"
            )

    print("\n[Фаза 3] Обучение нейросетевого парного верификатора (S vs C) с TTA (~3.5 минуты)...", flush=True)
    mdeb_path = model_dir / model_names[0].replace("/", "__")
    neural_oof_pair, neural_test_pair = train_neural_pairwise_sc_verifier(
        mdeb_path, train, test, y_train, folds, train_groups, test_groups,
        batch_size=args.batch_size, grad_accum=args.grad_accum
    )

    print("\n[Фаза 4] Финальная сборка супер-ансамбля и авто-калибровка 3^n декодера...", flush=True)
    full_oof_t = np.hstack([oof_v3, oof_v1]) if oof_v1 is not None else oof_v3
    full_test_t = np.hstack([test_v3, test_v1]) if test_v1 is not None else test_v3

    run_grandmaster_stacker_and_decoder(
        X_cpu_tr, X_cpu_te, full_oof_t, full_test_t,
        y_train, folds, train_groups, test_groups, test,
        "submission_transformer.csv",
        neural_oof_pair=neural_oof_pair,
        neural_test_pair=neural_test_pair,
    )
    print(f"\nПолный цикл успешно завершен за {time.time() - t0:.1f}с! Главный файл: submission_transformer.csv", flush=True)


if __name__ == "__main__":
    main()