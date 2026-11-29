"""Tune a saved row adapter on complete posts, with no gold labels in any prompt."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import get_cosine_schedule_with_warmup

from probe_post_order import pack_post
import run_solution as run


def train(args):
    run.helpers.prevent_windows_sleep()
    run.seed_everything(2027)
    started = time.monotonic()
    frame, _, train_path, _ = run.read_data(args.data_dir)
    metadata = json.loads((args.row_run / 'metrics.json').read_text(encoding='utf-8'))
    if metadata['train_sha'] != run.sha_file(train_path) or metadata['epochs'][-1]['epoch'] != 2:
        raise ValueError('The row adapter must be epoch 2 trained on these data')
    fit = frame.loc[run.group_folds(frame, 2027) != 0]
    posts = [g for _, g in fit.groupby('text', sort=False) if len(g) > 1]
    if not 0 < args.posts <= len(posts):
        raise ValueError('Invalid number of training posts')
    rng = np.random.default_rng(3512)
    selected = [posts[i].iloc[rng.permutation(len(posts[i]))]
                for i in rng.permutation(len(posts))[:args.posts]]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, device_map={'': 'cuda:0'}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    for name, module in base.named_modules():
        if 'norm' in name:
            module.to(torch.float32)
    base.enable_input_require_grads()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = PeftModel.from_pretrained(base, args.row_run / 'adapter_epoch_2', is_trainable=True)
    causal = model.get_base_model()
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'BCA']
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError('Each answer letter must be one token')
    head = causal.lm_head.weight[[ids[0] for ids in tokens]].detach()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=5e-5, weight_decay=.01, foreach=False)
    accumulation = 8
    updates = (len(selected) + accumulation - 1) // accumulation
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, updates // 10), updates)
    scaler = torch.amp.GradScaler('cuda')
    class_ids = dict(zip(run.LABELS, range(3)))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_start = time.monotonic()
    total_loss = 0.
    for step, group in enumerate(selected):
        ids, slots = pack_post(tokenizer, group.text.iloc[0], group.claim.tolist())
        if len(ids) > 1536:
            raise ValueError('Complete post exceeds the measured prompt limit')
        input_ids = torch.tensor([ids], device='cuda')
        truth = torch.tensor(group.label.map(class_ids).to_numpy(), device='cuda')
        block_size = min(accumulation, len(selected) - (step // accumulation) * accumulation)
        with torch.autocast('cuda', dtype=torch.float16):
            hidden = causal.model(input_ids=input_ids, use_cache=False).last_hidden_state[0, slots]
            logits = torch.nn.functional.linear(hidden, head).float()
            loss = torch.nn.functional.cross_entropy(logits, truth)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite post-level loss')
        scaler.scale(loss / block_size).backward()
        total_loss += float(loss.detach())
        if (step + 1) % accumulation == 0 or step + 1 == len(selected):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 24 == 0 or step + 1 == len(selected):
            print(f'{step+1}/{len(selected)} posts, loss {total_loss/(step+1):.4f}, '
                  f'{time.monotonic()-train_start:.1f}s', flush=True)
    model.save_pretrained(args.output / 'adapter_epoch_2', safe_serialization=True)
    report = {'posts': len(selected), 'rows': sum(map(len, selected)), 'updates': updates,
              'train_seconds': time.monotonic()-train_start,
              'wall_seconds': time.monotonic()-started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'train_sha': metadata['train_sha']}
    run.atomic_json(args.output / 'post_training.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir', 'model-dir', 'row-run', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--posts', type=int, default=200)
    train(parser.parse_args())
