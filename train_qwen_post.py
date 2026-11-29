"""Train an offline QLoRA classifier on full posts, with one answer slot per claim."""

import argparse
import itertools
import json
import os
from pathlib import Path
import socket
import time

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
from train_qwen_qlora import deny


SYSTEM = (
    'Проверь каждое утверждение по тексту поста. A — supported: подтверждены все '
    'существенные части. B — contradicted: текст прямо указывает другую дату, число, '
    'место, участника или противоположное действие. C — not_stated: сведений '
    'недостаточно, например не указана причина или дополнительная подробность. '
    'Для каждого номера укажи одну букву A, B или C.'
)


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
    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                       add_generation_prompt=True)
    slots = []
    for marker in markers[:len(order)]:
        ids.extend(marker)
        slots.append(len(ids)-1)
    return ids, slots, rows[list(order)]


def permutations(size, tta):
    order = tuple(range(size))
    if not tta:
        return [order]
    if size <= 3:
        return list(itertools.permutations(order))
    return [order[i:] + order[:i] for i in range(3)] + [order[::-1]]


def slot_logits(backbone, head, examples, pad_token):
    maximum = max(len(ids) for ids, _, _ in examples)
    if maximum > 1536:
        raise ValueError(f'Post uses {maximum} tokens, above the 1536-token budget')
    batch = [ids + [pad_token] * (maximum-len(ids)) for ids, _, _ in examples]
    masks = [[1] * len(ids) + [0] * (maximum-len(ids)) for ids, _, _ in examples]
    example_indices = [i for i, (_, slots, _) in enumerate(examples) for _ in slots]
    position_indices = [pos for _, slots, _ in examples for pos in slots]
    hidden = backbone(
        input_ids=torch.tensor(batch, device='cuda'),
        attention_mask=torch.tensor(masks, device='cuda'), use_cache=False,
    ).last_hidden_state[example_indices, position_indices]
    return torch.nn.functional.linear(hidden, head).float()


def infer(model, backbone, head, tokenizer, examples, size, batch_size):
    model.eval()
    values = np.zeros((size, 3))
    counts = np.zeros(size, dtype=np.int32)
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    last = time.monotonic()
    for i in range(0, len(order), batch_size):
        batch = [examples[j] for j in order[i:i+batch_size]]
        rows = np.concatenate([example[2] for example in batch])
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            log_probs = slot_logits(backbone, head, batch, tokenizer.pad_token_id).log_softmax(1)
        np.add.at(values, rows, log_probs.cpu().numpy())
        np.add.at(counts, rows, 1)
        if time.monotonic()-last >= 45:
            print(f'inference {i+len(batch)}/{len(order)} permutations', flush=True)
            last = time.monotonic()
    if np.any(counts==0):
        raise ValueError('Missing predictions for some claims')
    return softmax(values/counts[:, None], axis=1).astype('float32')


def train(args):
    socket.socket.connect = socket.create_connection = deny
    run.helpers.prevent_windows_sleep()
    run.seed_everything(2027)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use an empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    train, test, tr, te = run.read_data(args.data_dir)
    folds = run.group_folds(train, 2027)
    fit = train.loc[folds!=0].reset_index(drop=True)
    val = train.loc[folds==0].reset_index(drop=True)
    posts = collect_posts(fit)
    if args.smoke_test:
        smoke_rng = np.random.default_rng(693)
        posts = [posts[i] for i in smoke_rng.permutation(len(posts))[:32]]
        # Also include the posts with the largest input by character count.
        longest = sorted(collect_posts(fit), key=lambda p: len(p[0])+sum(map(len,p[1])))[-4:]
        posts.extend(longest)
        val = val.iloc[:48].copy()
    label_ids = dict(zip(run.LABELS, range(3)))
    target, val_target = [f.label.map(label_ids).to_numpy() for f in (fit, val)]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    markers = [tokenizer.encode(f'\n{i}:', add_special_tokens=False) for i in range(1,7)]
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'BCA']
    if any(len(ids)!=1 for ids in tokens):
        raise ValueError('Expected single-token labels')
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, device_map={'': 'cuda:0'}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    for name, module in model.named_modules():
        if 'norm' in name:
            module.to(torch.float32)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    tuned = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj'], task_type='CAUSAL_LM', bias='none'))
    backbone = model.model
    head = model.lm_head.weight[[ids[0] for ids in tokens]].detach()
    parameters = [p for p in tuned.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1.5e-4, weight_decay=.01, foreach=False)
    accumulation = 8//args.train_batch
    updates = int(np.ceil(len(posts)/8))*args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(.05*updates)), updates)
    scaler = torch.amp.GradScaler('cuda')
    validation = []
    if args.smoke_test:
        validation = [pack(tokenizer, post, tuple(range(len(post[2]))), markers)
                      for post in collect_posts(val)]
    metadata = {'train_sha': run.sha_file(tr), 'test_sha': run.sha_file(te),
                'train_rows': len(fit), 'sampled_training_posts': len(posts),
                'train_batch': args.train_batch, 'seed': 2027}
    records = []
    for epoch in range(args.epochs):
        rng = np.random.default_rng(2027+epoch)
        examples = [pack(tokenizer, posts[i], rng.permutation(len(posts[i][2])), markers)
                    for i in rng.permutation(len(posts))]
        # Within each shuffled training block, similar lengths minimize padding.
        examples = [record for i in range(0,len(examples),32)
                    for record in sorted(examples[i:i+32], key=lambda x: len(x[0]))]
        batches = [examples[i:i+args.train_batch] for i in range(0,len(examples),args.train_batch)]
        tuned.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.
        before = last = time.monotonic()
        for i, batch in enumerate(batches):
            rows = np.concatenate([record[2] for record in batch])
            y = torch.tensor(target[rows], device='cuda')
            divisor = min(accumulation, len(batches) - i//accumulation*accumulation)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = slot_logits(backbone, head, batch, tokenizer.pad_token_id)
                loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            scaler.scale(loss/divisor).backward()
            if (i+1)%accumulation==0 or i+1==len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters,1.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())
            if time.monotonic()-last >= 45 or i+1==len(batches):
                print(f'epoch {epoch+1}, {i+1}/{len(batches)} batches, '
                      f'loss {loss_sum/(i+1):.4f}, {time.monotonic()-before:.1f}s', flush=True)
                last = time.monotonic()
        train_seconds = time.monotonic()-before
        records.append({'epoch': epoch+1, 'train_loss': loss_sum/len(batches),
                        'train_seconds': train_seconds, 'seconds': time.monotonic()-start,
                        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                        'max_train_tokens': max(len(x[0]) for x in examples)})
        tuned.save_pretrained(args.output/f'adapter_epoch_{epoch+1}', safe_serialization=True)
        if args.smoke_test:
            val_prob = infer(tuned, backbone, head, tokenizer, validation, len(val), args.infer_batch)
            records[-1]['f1'] = f1_score(val_target, val_prob.argmax(1), average='macro')
        run.atomic_json(args.output/'progress.json', {**metadata, 'epochs': records})
        print(json.dumps(records[-1]), flush=True)
    if args.smoke_test or args.defer_tta:
        return
    for name, frame in [('validation_epoch_2', val), ('test_predictions', test)]:
        examples = [pack(tokenizer, post, order, markers)
                    for post in collect_posts(frame)
                    for order in permutations(len(post[2]), tta=True)]
        print(f'{name} permutation TTA: {len(examples)} prompts', flush=True)
        predictions = infer(tuned, backbone, head, tokenizer, examples, len(frame), args.infer_batch)
        run.atomic_npz(args.output/(name+'.npz'), ids=frame.id.to_numpy(dtype=str),
                       probabilities=predictions)
    run.atomic_json(args.output/'metrics.json', {
        'train_sha': run.sha_file(tr), 'test_sha': run.sha_file(te), 'epochs': records,
        'seconds': time.monotonic()-start, 'train_batch': args.train_batch,
        'infer_batch': args.infer_batch, 'seed': 2027,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--train-batch', type=int, choices=[1,2,4], default=2)
    parser.add_argument('--infer-batch', type=int, choices=[1,2,3,4], default=2)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--defer-tta', action='store_true')
    args = parser.parse_args()
    if args.smoke_test:
        args.epochs = 1
    train(args)
