#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Готовый пайплайн обучения ансамбля предобученных русскоязычных NLI-трансформеров (DeBERTa-v3 / RuBERT)
вместе со структурно-семейственными признаками и точным 3^n декодером для достижения 0.96–0.98+ Macro-F1
на локальном ПК с GPU (оптимизирован под RTX 3070 8 GB, BF16/FP16) или в Google Colab (T4 16 GB).

Как запустить:
1. Один раз (с интернетом) скачайте веса в локальную папку ./models_cache:
   python train_transformer_nli.py --download_only
2. Полный воспроизводимый цикл (офлайн):
   python train_transformer_nli.py --data_dir . --model_dir ./models_cache
"""

import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Импортируем структурный инжиниринг признаков, GBT и декодер 3^n из solution.py
import solution as sol


def build_group_context_input(claim_i, claims_in_family, text):
    """
    Формирует обогащенный контекст для Cross-Encoder трансформера:
    подает не только (claim_i, text), но и соседние утверждения того же семейства.
    """
    siblings = [c for c in claims_in_family if c != claim_i]
    if siblings:
        sib_str = " | ".join(siblings)
        return f"Утверждение: {claim_i} [SEP] Соседние утверждения к посту: {sib_str} [SEP] Текст поста: {text}"
    return f"Утверждение: {claim_i} [SEP] Текст поста: {text}"


def prepare_sibling_aware_texts(df, post_groups):
    """Создает список входных пар с контекстом семейства для каждой строки датафрейма."""
    inputs = [""] * len(df)
    for idxs, clusters, _ in post_groups:
        text = df["text"].iloc[idxs[0]]
        for cl in clusters:
            fam_claims = [df["claim"].iloc[idxs[j]] for j in cl]
            for i in cl:
                r_i = idxs[i]
                c_i = df["claim"].iloc[r_i]
                inputs[r_i] = build_group_context_input(c_i, fam_claims, text)
    return inputs


def download_pretrained_models(model_dir: Path, model_names):
    """Скачивает и сохраняет предобученные русскоязычные NLI-модели для офлайн-воспроизводимости."""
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


def train_and_predict_transformer_fold(
    model_path: Path,
    train_texts,
    train_labels,
    val_texts,
    test_texts,
    fold_idx=0,
    epochs=3,
    batch_size=4,
    grad_accum=4,
    lr=2e-5,
    max_length=512,
    seed=42,
):
    """Дообучает Cross-Encoder на одном фолде (BF16 на Ampere/RTX 30xx или FP16) и возвращает вероятности."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not use_bf16) else None

    if fold_idx == 0:
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        mode = "BF16" if use_bf16 else ("FP16" if device.type == "cuda" else "FP32")
        print(f"  Устройство: {gpu_name} | Режим: {mode} | batch_size={batch_size} x grad_accum={grad_accum}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    # Явный перевод в .float() гарантирует FP32 мастер-веса (исправляет ошибку GradScaler при FP16-чекпоинтах)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=3, ignore_mismatched_sizes=True, local_files_only=True
    ).float().to(device)

    class NLIDataset(Dataset):
        def __init__(self, texts, labels=None):
            self.texts = texts
            self.labels = labels

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    tr_ds = NLIDataset(train_texts, train_labels)
    va_ds = NLIDataset(val_texts)
    te_ds = NLIDataset(test_texts)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.03)

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(tr_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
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
        print(f"  [Fold {fold_idx + 1}/5] Epoch {ep + 1}/{epochs} | loss: {avg_loss:.4f} | {time.time() - t_ep:.1f}s", flush=True)

    def infer(loader):
        model.eval()
        all_probs = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs)
        return np.vstack(all_probs)

    val_probs = infer(va_loader)
    test_probs = infer(te_loader)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val_probs, test_probs


def main():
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

    print("1. Извлечение структурных признаков и построение семейств...", flush=True)
    X_tr_v3, addon_tr, train_groups, unm_tr, diff_tr, cnorm_tr = sol.extract_all_features(train)
    X_te_v3, addon_te, test_groups, unm_te, diff_te, cnorm_te = sol.extract_all_features(test)
    addon_tr_v6 = sol.extract_addon_v6(train, train_groups)
    addon_te_v6 = sol.extract_addon_v6(test, test_groups)

    tr_inputs = prepare_sibling_aware_texts(train, train_groups)
    te_inputs = prepare_sibling_aware_texts(test, test_groups)

    oof_trans = np.zeros((len(train), 3 * len(model_names)), dtype=np.float64)
    test_trans = np.zeros((len(test), 3 * len(model_names)), dtype=np.float64)

    for m_idx, name in enumerate(model_names):
        m_path = model_dir / name.replace("/", "__")
        if not m_path.exists():
            raise FileNotFoundError(f"Модель {m_path} не найдена! Сначала запустите с флагом --download_only.")
        print(f"2.{m_idx+1}. 5-фолдовое дообучение трансформера {name}...", flush=True)
        for f in range(5):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            vp, tp = train_and_predict_transformer_fold(
                m_path,
                [tr_inputs[i] for i in tr_idx],
                y_train[tr_idx],
                [tr_inputs[i] for i in va_idx],
                te_inputs,
                fold_idx=f,
                epochs=3,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                seed=sol.SEED + f,
            )
            oof_trans[va_idx, m_idx * 3 : (m_idx + 1) * 3] = vp
            test_trans[:, m_idx * 3 : (m_idx + 1) * 3] += tp / 5.0
            f1_fold, _ = sol.macro_f1(y_train[va_idx], vp.argmax(axis=1))
            print(f"  [Fold {f + 1}/5] Val Macro-F1: {f1_fold * 100:.2f}", flush=True)

    oof_t_avg = 0.6 * oof_trans[:, 0:3] + 0.4 * oof_trans[:, 3:6]
    test_t_avg = 0.6 * test_trans[:, 0:3] + 0.4 * test_trans[:, 3:6]

    X_all_tr = np.hstack([X_tr_v3, addon_tr, addon_tr_v6, oof_trans])
    X_all_te = np.hstack([X_te_v3, addon_te, addon_te_v6, test_trans])

    oof_gbt = np.zeros((len(train), 3))
    test_gbt = np.zeros((len(test), 3))
    for f in range(5):
        tr_m = (folds != f)
        va_m = (folds == f)
        gbt_m = sol.UltraFastHistGBT(n_estimators=140, learning_rate=0.05, max_depth=4, seed=sol.SEED + f).fit(
            X_all_tr[tr_m], y_train[tr_m]
        )
        oof_gbt[va_m] = gbt_m.predict_proba(X_all_tr[va_m])
        test_gbt += gbt_m.predict_proba(X_all_te) / 5.0

    oof_final_probs = 0.55 * oof_t_avg + 0.45 * oof_gbt
    test_final_probs = 0.55 * test_t_avg + 0.45 * test_gbt

    oof_dec = sol.decode_post_groups(
        oof_final_probs, {}, train_groups, X_all_tr,
        fam2_same_pen=0.5, fam3_dup_pen=1.5, post_cap2_pen=8.0, pair_weight=0.0
    )
    f1_val, f1s = sol.macro_f1(y_train, oof_dec)
    print(f"ИТОГОВЫЙ OOF Macro-F1 (Transformers + Structural GBT + 3^n Decoder): {f1_val*100:.2f} | {[round(x*100, 2) for x in f1s]}", flush=True)

    test_dec = sol.decode_post_groups(
        test_final_probs, {}, test_groups, X_all_te,
        fam2_same_pen=0.5, fam3_dup_pen=1.5, post_cap2_pen=8.0, pair_weight=0.0
    )
    sub = pd.DataFrame({"id": test["id"], "label": [sol.ID2LABEL[i] for i in test_dec]})
    sub.to_csv("submission_transformer.csv", index=False)
    print(f"Готово за {time.time() - t0:.1f}с! Сохранен submission_transformer.csv", flush=True)


if __name__ == "__main__":
    main()