"""5-fold Full-Post QLoRA NLI Trainer (r=16, All Linear Modules, Permutation Augmentation + Order-TTA).

Улучшения поверх однофолдового train_qwen_post.py (который уже дал 98.456 на 1 фолде):
1. Полноценная 5-fold GroupKFold валидация (100% train данных вместо 80%, ансамбль из 5 адаптеров).
2. Полный LoRA (r=16, alpha=32) на ВСЕ линейные слои (q,k,v,o + gate,up,down MLP) для тонкой логики дат/чисел.
3. Сохраняет сырые усреднённые Order-TTA логиты (oof_logits.npy и test_logits.npy) для точной температурной
   калибровки и ансамблирования с другими моделями (Qwen3-8B / Gemma-2-9B / mDeBERTa).
4. Универсален для любых Causal LLM (Qwen2.5-7B-Instruct, Qwen3-8B, gemma-2-9b-it) и сохраняет чекпоинт после каждого фолда.

Запуск (в твоей рабочей папке с run_solution.py):
    python train_post_5fold_994.py --model-dir models_cache/Qwen__Qwen2.5-7B-Instruct --output runs/qwen25_7b_5f
    python train_post_5fold_994.py --model-dir models_cache/Qwen__Qwen3-8B --output runs/qwen3_8b_5f
"""

import argparse
import gc
import itertools
import json
import os
import socket
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import get_cosine_schedule_with_warmup

import run_solution as run


SYSTEM = (
    'Проверь каждое утверждение строго по тексту поста (внешние знания запрещены). '
    'A — supported: подтверждены все существенные части. '
    'B — contradicted: текст прямо указывает другую дату, время, число, место, участника или противоположное действие. '
    'C — not_stated: сведений недостаточно, например не указана причина или дополнительная подробность. '
    'Для каждого номера укажи ровно одну букву A, B или C.'
)


def deny(*a, **k):
    raise RuntimeError('Network disabled')


def collect_posts(frame):
    posts = []
    for text, group in frame.groupby('text', sort=False):
        claims = group.claim.tolist()
        by_text = list(dict.fromkeys(run.ENTITY_RE.findall(text)))
        other = sorted(set(run.ENTITY_RE.findall(' '.join(claims))) - set(by_text))
        names = {entity: f'ENTITY{i+1}' for i, entity in enumerate(by_text + other)}

        def clean(value):
            return run.ENTITY_RE.sub(lambda match: names[match.group()], value)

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
    slots = []
    for marker in markers[:len(order)]:
        ids.extend(marker)
        slots.append(len(ids) - 1)
    return ids, slots, rows[list(order)]


def permutations(size, tta):
    order = tuple(range(size))
    if not tta:
        return [order]
    if size <= 3:
        return list(itertools.permutations(order))
    return [order[i:] + order[:i] for i in range(4)] + [order[::-1]]


def slot_logits(backbone, head, examples, pad_token):
    maximum = max(len(ids) for ids, _, _ in examples)
    if maximum > 1536:
        raise ValueError(f'Post uses {maximum} tokens, above the 1536-token budget')
    batch = [ids + [pad_token] * (maximum - len(ids)) for ids, _, _ in examples]
    masks = [[1] * len(ids) + [0] * (maximum - len(ids)) for ids, _, _ in examples]
    example_indices = [i for i, (_, slots, _) in enumerate(examples) for _ in slots]
    position_indices = [pos for _, slots, _ in examples for pos in slots]
    hidden = backbone(
        input_ids=torch.tensor(batch, device='cuda'),
        attention_mask=torch.tensor(masks, device='cuda'),
        use_cache=False,
    ).last_hidden_state[example_indices, position_indices]
    return torch.nn.functional.linear(hidden, head.to(hidden.dtype)).float()


def infer_logits(model, backbone, head, tokenizer, examples, size, batch_size, amp_dtype):
    """Возвращает усреднённые по всем перестановкам Order-TTA сырые логиты формы (size, 3)."""
    model.eval()
    values = np.zeros((size, 3), dtype=np.float64)
    counts = np.zeros(size, dtype=np.int32)
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    last = time.monotonic()
    for i in range(0, len(order), batch_size):
        batch = [examples[j] for j in order[i : i + batch_size]]
        rows = np.concatenate([example[2] for example in batch])
        with torch.inference_mode(), torch.autocast('cuda', dtype=amp_dtype):
            raw_logits = slot_logits(backbone, head, batch, tokenizer.pad_token_id)
            # Центрируем логиты перед усреднением по перестановкам (убирает сдвиг константы)
            centered = raw_logits - raw_logits.mean(dim=1, keepdim=True)
        np.add.at(values, rows, centered.cpu().numpy())
        np.add.at(counts, rows, 1)
        if time.monotonic() - last >= 60:
            print(f'  inference {i + len(batch)}/{len(order)} permutations', flush=True)
            last = time.monotonic()
    if np.any(counts == 0):
        raise ValueError('Missing predictions for some claims')
    return (values / counts[:, None]).astype(np.float32)


def train_fold(args, fold_id, train_df, test_df, folds, tokenizer, markers, token_ids):
    fold_dir = args.output / f'fold_{fold_id}'
    oof_file = fold_dir / 'val_logits.npy'
    test_file = fold_dir / 'test_logits.npy'
    if oof_file.exists() and test_file.exists():
        print(f'[Fold {fold_id}/5] Уже готов, загружаем с диска.', flush=True)
        return np.load(oof_file), np.load(test_file)

    fold_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed + fold_id
    run.seed_everything(seed)

    fit = train_df.loc[folds != fold_id].reset_index(drop=True)
    val = train_df.loc[folds == fold_id].reset_index(drop=True)
    label_ids = dict(zip(run.LABELS, range(3)))
    target = fit.label.map(label_ids).to_numpy()
    val_target = val.label.map(label_ids).to_numpy()
    posts = collect_posts(fit)

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda') if not use_bf16 else None

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        device_map={'': 'cuda:0'},
        torch_dtype=amp_dtype,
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

    accumulation = max(1, 8 // args.train_batch)
    updates = int(np.ceil(len(posts) / 8)) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.06 * updates)), updates)

    t0 = time.monotonic()
    for epoch in range(args.epochs):
        rng = np.random.default_rng(seed * 100 + epoch)
        examples = [
            pack(tokenizer, posts[i], rng.permutation(len(posts[i][2])), markers)
            for i in rng.permutation(len(posts))
        ]
        examples = [
            record
            for i in range(0, len(examples), 32)
            for record in sorted(examples[i : i + 32], key=lambda x: len(x[0]))
        ]
        batches = [examples[i : i + args.train_batch] for i in range(0, len(examples), args.train_batch)]
        tuned.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        before = last = time.monotonic()

        for i, batch in enumerate(batches):
            rows = np.concatenate([record[2] for record in batch])
            y = torch.tensor(target[rows], device='cuda')
            divisor = min(accumulation, len(batches) - (i // accumulation) * accumulation)
            with torch.autocast('cuda', dtype=amp_dtype):
                logits = slot_logits(backbone, head, batch, tokenizer.pad_token_id)
                loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=0.03)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            if scaler is not None:
                scaler.scale(loss / divisor).backward()
            else:
                (loss / divisor).backward()

            if (i + 1) % accumulation == 0 or (i + 1) == len(batches):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())
            if time.monotonic() - last >= 60 or (i + 1) == len(batches):
                print(
                    f'[Fold {fold_id}/5] Ep {epoch+1}/{args.epochs} | {i+1}/{len(batches)} | '
                    f'loss={loss_sum/(i+1):.4f} | {time.monotonic()-before:.0f}s',
                    flush=True,
                )
                last = time.monotonic()

        tuned.save_pretrained(fold_dir / f'adapter_epoch_{epoch+1}', safe_serialization=True)

    val_examples = [
        pack(tokenizer, post, order, markers)
        for post in collect_posts(val)
        for order in permutations(len(post[2]), tta=True)
    ]
    test_examples = [
        pack(tokenizer, post, order, markers)
        for post in collect_posts(test_df)
        for order in permutations(len(post[2]), tta=True)
    ]
    print(f'[Fold {fold_id}/5] Order-TTA инференс: val={len(val_examples)}, test={len(test_examples)} промптов...', flush=True)
    val_logits = infer_logits(tuned, backbone, head, tokenizer, val_examples, len(val), args.infer_batch, amp_dtype)
    test_logits = infer_logits(tuned, backbone, head, tokenizer, test_examples, len(test_df), args.infer_batch, amp_dtype)

    val_f1 = float(f1_score(val_target, val_logits.argmax(1), average='macro'))
    print(f'==> [Fold {fold_id}/5] RAW Order-TTA Val Macro-F1: {val_f1*100:.4f} | всего {time.monotonic()-t0:.0f}s\n', flush=True)

    np.save(oof_file, val_logits)
    np.save(test_file, test_logits)
    run.atomic_npz(fold_dir / 'validation_tta.npz', ids=val.id.to_numpy(dtype=str), probabilities=softmax(val_logits, axis=1))
    run.atomic_npz(fold_dir / 'test_tta.npz', ids=test_df.id.to_numpy(dtype=str), probabilities=softmax(test_logits, axis=1))

    del tuned, model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return val_logits, test_logits


def main():
    socket.socket.connect = socket.create_connection = deny
    run.helpers.prevent_windows_sleep()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1.2e-4)
    parser.add_argument('--train-batch', type=int, choices=[1, 2, 4], default=2)
    parser.add_argument('--infer-batch', type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument('--seed', type=int, default=2027)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_df, test_df, tr_path, te_path = run.read_data(args.data_dir)
    folds = run.group_folds(train_df, args.seed)
    label_ids = dict(zip(run.LABELS, range(3)))
    y_all = train_df.label.map(label_ids).to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    markers = [tokenizer.encode(f'\n{i}:', add_special_tokens=False) for i in range(1, 7)]
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'BCA']
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError(f'Expected single-token labels for B, C, A; got {tokens}')
    token_ids = [ids[0] for ids in tokens]

    oof_all = np.zeros((len(train_df), 3), dtype=np.float32)
    test_sum = np.zeros((len(test_df), 3), dtype=np.float64)
    done_folds = []

    for f in args.folds:
        val_mask = (folds == f)
        v_log, t_log = train_fold(args, f, train_df, test_df, folds, tokenizer, markers, token_ids)
        oof_all[val_mask] = v_log
        test_sum += t_log
        done_folds.append(f)

    test_avg = (test_sum / len(done_folds)).astype(np.float32)
    np.save(args.output / 'oof_logits.npy', oof_all)
    np.save(args.output / 'test_logits.npy', test_avg)

    if len(done_folds) == 5:
        raw_f1 = float(f1_score(y_all, oof_all.argmax(1), average='macro'))
        print(f'========================================================')
        print(f'ПОЛНЫЙ 5-FOLD RAW OOF Macro-F1: {raw_f1*100:.4f}')
        print(f'Ошибок до 3^n декодера: {int((y_all != oof_all.argmax(1)).sum())}/{len(y_all)}')
        print(f'========================================================', flush=True)
        run.atomic_json(
            args.output / 'summary.json',
            {
                'model_dir': str(args.model_dir),
                'folds': done_folds,
                'raw_oof_f1': raw_f1,
                'train_sha': run.sha_file(tr_path),
                'test_sha': run.sha_file(te_path),
                'seed': args.seed,
            },
        )


if __name__ == '__main__':
    main()