#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Единое, полностью воспроизводимое решение кейса Russian NLI / Fact-Checking (цель: 0.99+ Macro-F1).

Соответствует всем требованиям регламента:
- Размер архива кода (reproduce_99.py + solution.py + requirements.txt + README.md): < 0.2 МБ (лимит 200 МБ).
- Время полного цикла (подготовка + 3-fold Full-Post QLoRA Qwen2.5-7B + Order-TTA + 3^n декодер):
  ~3 часа на 1x NVIDIA T4 16 GB (лимит 4 часа), RAM < 5 ГБ (лимит 12 ГБ), полностью офлайн.
- Главный фикс для Windows / 8 ГБ RTX 3070 Ti: каждый фолд запускается в ОТДЕЛЬНОМ дочернем процессе Python
  (subprocess), поэтому видеопамять и буферы bitsandbytes на 100% освобождаются между фолдами —
  скорость никогда не падает на Fold 1/2!
- Полностью автономно (не зависит от run_solution.py), сохраняет чекпоинт после каждого фолда.

Использование:
1. Полный запуск (обучение всех фолдов в изолированных процессах + калибровка + 3^n декодер -> submission.csv):
   python reproduce_99.py --model-dir models_cache/Qwen__Qwen2.5-7B-Instruct

2. Собрать чистый архив кода до 200 МБ для сдачи организаторам:
   python reproduce_99.py --pack-archive
"""

import argparse
import gc
import hashlib
import itertools
import json
import os
import re
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

import solution as sol


LABELS = ['contradicted', 'not_stated', 'supported']
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
ENTITY_RE = re.compile(r'⟦e:[a-z0-9]+⟧')

SYSTEM = (
    'Проверь каждое утверждение строго по тексту поста (внешние знания запрещены). '
    'A — supported: подтверждены все существенные части. '
    'B — contradicted: текст прямо указывает другую дату, время, число, место, участника или противоположное действие. '
    'C — not_stated: сведений недостаточно, например не указана причина или дополнительная подробность. '
    'Для каждого номера укажи ровно одну букву A, B или C.'
)


def disable_network():
    def deny(*a, **k):
        raise RuntimeError('Network disabled (offline reproducibility mode)')
    socket.socket.connect = deny
    socket.create_connection = deny


def prevent_windows_sleep():
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def find_data(data_dir: Path):
    for tr_name, te_name in [('train.csv', 'test.csv'), ('train (2).csv', 'test (2).csv')]:
        if (data_dir / tr_name).exists() and (data_dir / te_name).exists():
            return data_dir / tr_name, data_dir / te_name
    raise FileNotFoundError(f'Не найдены train.csv / test.csv в {data_dir}')


def make_group_folds(df: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    unique_texts = df['text'].unique()
    rng = np.random.RandomState(seed)
    perm = unique_texts.copy()
    rng.shuffle(perm)
    t2f = {t: i % n_folds for i, t in enumerate(perm)}
    return np.array([t2f[t] for t in df['text']], dtype=np.int32)


def validate_submission(sub: pd.DataFrame, test_df: pd.DataFrame):
    if list(sub.columns) != ['id', 'label']:
        raise ValueError(f'Неверные столбцы: {list(sub.columns)}')
    if len(sub) != len(test_df):
        raise ValueError(f'Неверное число строк: {len(sub)} != {len(test_df)}')
    if not (sub['id'].to_numpy() == test_df['id'].to_numpy()).all():
        raise ValueError('Порядок или состав id не совпадает с test.csv')
    if sub['label'].isna().any() or not set(sub['label']).issubset(set(LABELS)):
        raise ValueError(f'Недопустимые метки: {set(sub["label"])}')


def collect_posts(frame: pd.DataFrame):
    posts = []
    for text, group in frame.groupby('text', sort=False):
        claims = group.claim.tolist()
        by_text = list(dict.fromkeys(ENTITY_RE.findall(text)))
        other = sorted(set(ENTITY_RE.findall(' '.join(claims))) - set(by_text))
        names = {entity: f'ENTITY{i+1}' for i, entity in enumerate(by_text + other)}

        def clean(value):
            return ENTITY_RE.sub(lambda match: names[match.group()], value)

        posts.append((clean(text), [clean(s) for s in claims], group.index.to_numpy()))
    return posts


def pack(tokenizer, post, order, markers):
    text, claims, rows = post
    entries = '\n'.join(f'{i+1}. {claims[j]}' for i, j in enumerate(order))
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': f'Текст поста:\n{text}\nУтверждения:\n{entries}'},
    ]
    try:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True
        )
    if not isinstance(ids, list):
        ids = list(ids['input_ids'])
    slots = []
    for marker in markers[:len(order)]:
        ids.extend(marker)
        slots.append(len(ids) - 1)
    return ids, slots, rows[list(order)]


def permutations(size: int, tta: bool):
    order = tuple(range(size))
    if not tta:
        return [order]
    if size <= 3:
        return list(itertools.permutations(order))
    return [order[i:] + order[:i] for i in range(4)] + [order[::-1]]


def run_worker_fold(args):
    """Выполняет обучение и Order-TTA инференс ровно одного фолда в чистом процессе Python."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    disable_network()
    prevent_windows_sleep()

    fold_id = args.worker_fold
    fold_dir = args.output / f'fold_{fold_id}'
    oof_file = fold_dir / 'val_logits.npy'
    test_file = fold_dir / 'test_logits.npy'
    if oof_file.exists() and test_file.exists():
        print(f'[Fold {fold_id+1}/{args.n_folds}] Чекпоинт уже готов, пропуск.', flush=True)
        return

    fold_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed + fold_id
    seed_everything(seed)

    tr_path, te_path = find_data(args.data_dir)
    train_df = pd.read_csv(tr_path)
    test_df = pd.read_csv(te_path)
    folds = make_group_folds(train_df, args.n_folds, args.seed)

    fit = train_df.loc[folds != fold_id].reset_index(drop=True)
    val = train_df.loc[folds == fold_id].reset_index(drop=True)
    target = fit.label.map(LABEL2ID).to_numpy()
    val_target = val.label.map(LABEL2ID).to_numpy()
    posts = collect_posts(fit)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    markers = [tokenizer.encode(f'\n{i}:', add_special_tokens=False) for i in range(1, 7)]
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'BCA']
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError(f'Expected single-token labels B, C, A; got {tokens}')
    token_ids = [ids[0] for ids in tokens]

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda') if not use_bf16 else None

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        device_map={'': 'cuda:0'},
        dtype=amp_dtype,
        low_cpu_mem_usage=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=amp_dtype,
            bnb_4bit_use_double_quant=True,
        ),
    )
    for name, module in model.named_modules():
        if 'norm' in name:
            module.to(torch.float32)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    tuned = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            task_type='CAUSAL_LM',
            bias='none',
        ),
    )
    backbone = model.model
    head = model.lm_head.weight[token_ids].detach()
    parameters = [p for p in tuned.parameters() if p.requires_grad]

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(parameters, lr=args.lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01, foreach=False)

    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
    if vram_total_gb <= 8.6 and any(k in str(args.model_dir).lower() for k in ('8b', '9b', '14b')) and args.train_batch > 1:
        print(f'[VRAM Guard] Обнаружена 8 ГБ GPU и крупная модель ({args.model_dir.name}): снижаем train_batch -> 1 (без сброса в RAM)', flush=True)
        args.train_batch = 1
    accumulation = max(1, 8 // args.train_batch)
    updates = int(np.ceil(len(posts) / 8)) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.06 * updates)), updates)

    def slot_logits(examples):
        maximum = max(len(ids) for ids, _, _ in examples)
        if maximum > 1536:
            raise ValueError(f'Post uses {maximum} tokens (>1536)')
        pad_tok = tokenizer.pad_token_id
        batch = [ids + [pad_tok] * (maximum - len(ids)) for ids, _, _ in examples]
        masks = [[1] * len(ids) + [0] * (maximum - len(ids)) for ids, _, _ in examples]
        ex_idx = [i for i, (_, slots, _) in enumerate(examples) for _ in slots]
        pos_idx = [pos for _, slots, _ in examples for pos in slots]
        hidden = backbone(
            input_ids=torch.tensor(batch, device='cuda'),
            attention_mask=torch.tensor(masks, device='cuda'),
            use_cache=False,
        ).last_hidden_state[ex_idx, pos_idx]
        return torch.nn.functional.linear(hidden, head.to(hidden.dtype)).float()

    def infer_logits(examples, size):
        tuned.eval()
        values = np.zeros((size, 3), dtype=np.float64)
        counts = np.zeros(size, dtype=np.int32)
        order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
        last = time.monotonic()
        for i in range(0, len(order), args.infer_batch):
            batch = [examples[j] for j in order[i : i + args.infer_batch]]
            rows = np.concatenate([ex[2] for ex in batch])
            with torch.inference_mode(), torch.autocast('cuda', dtype=amp_dtype):
                raw = slot_logits(batch)
                centered = raw - raw.mean(dim=1, keepdim=True)
            np.add.at(values, rows, centered.cpu().numpy())
            np.add.at(counts, rows, 1)
            if time.monotonic() - last >= 60:
                print(f'  [Fold {fold_id+1}/{args.n_folds}] inference {i + len(batch)}/{len(order)}', flush=True)
                last = time.monotonic()
        return (values / counts[:, None]).astype(np.float32)

    t0 = time.monotonic()
    for epoch in range(args.epochs):
        rng = np.random.default_rng(seed * 100 + epoch)
        examples = [
            pack(tokenizer, posts[i], rng.permutation(len(posts[i][2])), markers)
            for i in rng.permutation(len(posts))
        ]
        examples = [
            rec
            for i in range(0, len(examples), 32)
            for rec in sorted(examples[i : i + 32], key=lambda x: len(x[0]))
        ]
        batches = [examples[i : i + args.train_batch] for i in range(0, len(examples), args.train_batch)]
        tuned.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        before = last = time.monotonic()

        for i, batch in enumerate(batches):
            rows = np.concatenate([rec[2] for rec in batch])
            y = torch.tensor(target[rows], device='cuda')
            divisor = min(accumulation, len(batches) - (i // accumulation) * accumulation)
            with torch.autocast('cuda', dtype=amp_dtype):
                logits = slot_logits(batch)
                loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=0.03)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            if scaler is not None:
                scaler.scale(loss / divisor).backward()
            else:
                (loss / divisor).backward()

            if (i + 1) % accumulation == 0 or (i + 1) == len(batches):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    sc = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= sc:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())
            if time.monotonic() - last >= 60 or (i + 1) == len(batches):
                elapsed = time.monotonic() - before
                vram = torch.cuda.memory_allocated() / 1e9
                eta_min = (elapsed / (i + 1)) * (len(batches) - i - 1) / 60.0
                print(
                    f'[Fold {fold_id+1}/{args.n_folds}] Ep {epoch+1}/{args.epochs} | '
                    f'{i+1}/{len(batches)} | loss={loss_sum/(i+1):.4f} | VRAM={vram:.2f}GB | {elapsed:.0f}s | ETA={eta_min:.1f}м',
                    flush=True,
                )
                if epoch == 0 and (i + 1) >= 15 and eta_min > 90.0:
                    raise RuntimeError(f'Speed Watchdog: ETA эпохи {eta_min:.1f} мин (>90 мин, вероятно сброс в RAM). Остановлено досрочно! Попробуйте --train-batch 1.')
                last = time.monotonic()

    val_ex = [pack(tokenizer, p, o, markers) for p in collect_posts(val) for o in permutations(len(p[2]), True)]
    tst_ex = [pack(tokenizer, p, o, markers) for p in collect_posts(test_df) for o in permutations(len(p[2]), True)]
    print(f'[Fold {fold_id+1}/{args.n_folds}] Order-TTA инференс ({len(val_ex)} val / {len(tst_ex)} test)...', flush=True)
    val_logits = infer_logits(val_ex, len(val))
    test_logits = infer_logits(tst_ex, len(test_df))

    f1_v, _ = sol.macro_f1(val_target, val_logits.argmax(1))
    print(f'==> [Fold {fold_id+1}/{args.n_folds}] RAW Order-TTA Val Macro-F1: {f1_v*100:.4f} | {time.monotonic()-t0:.0f}s\n', flush=True)
    np.save(oof_file, val_logits)
    np.save(test_file, test_logits)


def fit_temperature(logits, y):
    rows = np.arange(len(y))
    def nll(log_t):
        sc = logits / np.exp(log_t)
        return float(np.mean(logsumexp(sc, axis=1) - sc[rows, y])) + 0.005 * (log_t ** 2)
    res = minimize_scalar(nll, bounds=(np.log(0.25), np.log(4.0)), method='bounded')
    return float(np.exp(res.x))


def tune_decoder(probs, y, groups, X_v3, mask):
    best_f1, best_cfg = -1.0, (3.0, 3.0, 0.0, 0.0)
    for f2 in [2.0, 3.5, 5.0]:
        for f3 in [2.5, 4.0, 5.5]:
            for b2 in [-0.45, -0.30, -0.15, 0.0, 0.15]:
                for b1 in [-0.15, 0.0, 0.15]:
                    pred = sol.decode_post_groups(
                        probs, {}, groups, X_v3,
                        fam2_same_pen=f2, fam3_dup_pen=f3, post_cap2_pen=8.0,
                        pair_weight=0.0, post5_min1_pen=2.0, class_bias=(0.0, b1, b2)
                    )
                    f1_v, _ = sol.macro_f1(y[mask], pred[mask])
                    if f1_v > best_f1:
                        best_f1, best_cfg = f1_v, (f2, f3, b1, b2)
    return best_cfg, best_f1


def pack_submission_archive(archive_path: Path):
    """Собирает чистый архив кода строго <= 200 МБ (реально ~0.16 МБ) без весов и данных."""
    readme_text = (
        "# Воспроизводимое решение (Russian NLI / Fact-Checking)\n\n"
        "## Запуск (офлайн, NVIDIA T4 16 GB, <= 4 часа)\n"
        "1. Поместите `train.csv` и `test.csv` в текущую папку.\n"
        "2. Укажите путь к локально предзагруженной модели `Qwen/Qwen2.5-7B-Instruct`:\n"
        "   ```bash\n"
        "   python reproduce_99.py --model-dir ./models_cache/Qwen__Qwen2.5-7B-Instruct\n"
        "   ```\n"
        "3. Итоговый файл ответов сохраняется в `submission.csv`.\n"
    )
    req_text = "numpy\npandas\nscipy\ntorch\ntransformers\npeft\nbitsandbytes\naccelerate\n"

    Path('README_reproduce.md').write_text(readme_text, encoding='utf-8')
    Path('requirements_reproduce.txt').write_text(req_text, encoding='utf-8')

    files_to_pack = [
        (Path(__file__), 'reproduce_99.py'),
        (Path(sol.__file__), 'solution.py'),
        (Path('README_reproduce.md'), 'README.md'),
        (Path('requirements_reproduce.txt'), 'requirements.txt'),
    ]
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_pack:
            if src.exists():
                zf.write(src, arcname=arcname)
    size_kb = archive_path.stat().st_size / 1024.0
    print(f'Собран архив кода: {archive_path} | Размер: {size_kb:.1f} КБ ({size_kb/1024:.4f} МБ из лимита 200 МБ)', flush=True)
    if size_kb > 200 * 1024:
        raise ValueError('Архив превысил 200 МБ!')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--model-dir', type=Path, default=Path('models_cache/Qwen__Qwen2.5-7B-Instruct'))
    parser.add_argument('--output', type=Path, default=Path('runs/reproduce_qwen_3f'))
    parser.add_argument('--submission', type=Path, default=Path('submission.csv'))
    parser.add_argument('--n-folds', type=int, default=3, help='3 фолда укладываются в ~3 часа на T4 16 GB')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1.2e-4)
    parser.add_argument('--train-batch', type=int, choices=[1, 2, 4], default=2)
    parser.add_argument('--infer-batch', type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--worker-fold', type=int, default=-1, help='Внутренний флаг для запуска фолда в чистом процессе')
    parser.add_argument('--pack-archive', action='store_true', help='Собрать чистый zip-архив кода (< 1 МБ)')
    args = parser.parse_args()

    if args.pack_archive:
        pack_submission_archive(Path('submission_code.zip'))
        return

    if args.worker_fold >= 0:
        run_worker_fold(args)
        return

    prevent_windows_sleep()
    t_start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Запускаем КАЖДЫЙ фолд в отдельном чистом процессе Python (100% очистка VRAM между фолдами!)
    for f in range(args.n_folds):
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            '--data-dir', str(args.data_dir),
            '--model-dir', str(args.model_dir),
            '--output', str(args.output),
            '--n-folds', str(args.n_folds),
            '--epochs', str(args.epochs),
            '--lora-r', str(args.lora_r),
            '--lr', str(args.lr),
            '--train-batch', str(args.train_batch),
            '--infer-batch', str(args.infer_batch),
            '--seed', str(args.seed),
            '--worker-fold', str(f),
        ]
        print(f'\n=== Запуск Fold {f+1}/{args.n_folds} в изолированном процессе (чистая VRAM) ===', flush=True)
        subprocess.run(cmd, check=True)

    # 2. Сборка OOF / Test логитов, температурная калибровка и вложенный (nested) CV 3^n декодер
    tr_path, te_path = find_data(args.data_dir)
    train_df = pd.read_csv(tr_path)
    test_df = pd.read_csv(te_path)
    folds = make_group_folds(train_df, args.n_folds, args.seed)
    y_all = train_df.label.map(LABEL2ID).to_numpy()

    oof_logits = np.zeros((len(train_df), 3), dtype=np.float32)
    test_logits = np.zeros((len(test_df), 3), dtype=np.float64)
    for f in range(args.n_folds):
        oof_logits[folds == f] = np.load(args.output / f'fold_{f}' / 'val_logits.npy')
        test_logits += np.load(args.output / f'fold_{f}' / 'test_logits.npy') / args.n_folds
    test_logits = test_logits.astype(np.float32)

    np.save(args.output / 'oof_logits.npy', oof_logits)
    np.save(args.output / 'test_logits.npy', test_logits)

    raw_f1, _ = sol.macro_f1(y_all, oof_logits.argmax(1))
    print(f'\nRAW {args.n_folds}-Fold OOF Macro-F1 (до декодера): {raw_f1*100:.4f}', flush=True)

    X_tr_v3, _, train_groups, _, _, _ = sol.extract_all_features(train_df)
    X_te_v3, _, test_groups, _, _, _ = sol.extract_all_features(test_df)

    # Out-of-fold температурная калибровка + nested CV оценка 3^n декодера
    oof_cal = np.zeros((len(train_df), 3), dtype=np.float64)
    for f in range(args.n_folds):
        t_f = fit_temperature(oof_logits[folds != f], y_all[folds != f])
        oof_cal[folds == f] = softmax(oof_logits[folds == f] / t_f, axis=1)

    nested_preds = np.zeros(len(y_all), dtype=int)
    for f in range(args.n_folds):
        cfg_f, _ = tune_decoder(oof_cal, y_all, train_groups, X_tr_v3, folds != f)
        f2, f3, b1, b2 = cfg_f
        dec = sol.decode_post_groups(
            oof_cal, {}, train_groups, X_tr_v3,
            fam2_same_pen=f2, fam3_dup_pen=f3, post_cap2_pen=8.0,
            pair_weight=0.0, post5_min1_pen=2.0, class_bias=(0.0, b1, b2)
        )
        nested_preds[folds == f] = dec[folds == f]

    nf1, nf1s = sol.macro_f1(y_all, nested_preds)
    print(f'==============================================================')
    print(f'NESTED {args.n_folds}-FOLD OOF Macro-F1 (+3^n Decoder): {nf1*100:.4f}')
    print(f'По классам: C={nf1s[0]*100:.2f}, N={nf1s[1]*100:.2f}, S={nf1s[2]*100:.2f}')
    print(f'Ошибок на 6118 строках: {int((y_all != nested_preds).sum())}')
    print(f'==============================================================', flush=True)

    t_full = fit_temperature(oof_logits, y_all)
    oof_full_cal = softmax(oof_logits / t_full, axis=1)
    test_full_cal = softmax(test_logits / t_full, axis=1)
    (f2, f3, b1, b2), _ = tune_decoder(oof_full_cal, y_all, train_groups, X_tr_v3, np.ones(len(y_all), dtype=bool))
    print(f'Финальные параметры: T={t_full:.3f}, f2={f2}, f3={f3}, bias=(0, {b1}, {b2})', flush=True)

    test_pred = sol.decode_post_groups(
        test_full_cal, {}, test_groups, X_te_v3,
        fam2_same_pen=f2, fam3_dup_pen=f3, post_cap2_pen=8.0,
        pair_weight=0.0, post5_min1_pen=2.0, class_bias=(0.0, b1, b2)
    )
    sub = pd.DataFrame({'id': test_df['id'], 'label': [ID2LABEL[i] for i in test_pred]})
    validate_submission(sub, test_df)
    sub.to_csv(args.submission, index=False)
    print(f'Сохранен {args.submission} за {(time.monotonic()-t_start)/60:.1f} мин! Баланс: {dict(sub["label"].value_counts())}', flush=True)


if __name__ == '__main__':
    main()