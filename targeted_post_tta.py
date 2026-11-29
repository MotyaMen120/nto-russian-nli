"""Selective post-level inference with the same trained adapter; all inputs are local."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from scipy.special import softmax
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from probe_post_order import pack_post
import qwen_family as family
import run_solution as run


def select_posts(frame, probabilities):
    ordered = np.sort(probabilities, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    groups = [g for _, g in frame.groupby('text', sort=False) if len(g) > 1]
    groups.sort(key=lambda g: (margin[g.index].min(), g.id.min()))
    return groups[:int(np.ceil(.1 * len(groups)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['data-dir', 'model-dir', 'run', 'probabilities', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--gate', type=Path, help='Optional list of post IDs selected by the decoder')
    parser.add_argument('--batch-size', type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    run.helpers.prevent_windows_sleep()
    run.seed_everything(2027)
    train, test, tr, te = run.read_data(args.data_dir)
    val = train.loc[run.group_folds(train, 2027) == 0].reset_index(drop=True)
    meta = json.loads((args.probabilities / 'metrics.json').read_text())
    if meta['train_sha'] != run.sha_file(tr) or meta['test_sha'] != run.sha_file(te):
        raise ValueError('Input data do not match cached probabilities')
    gate = json.loads(args.gate.read_text(encoding='utf-8')) if args.gate else None
    if gate and any(gate[k] != meta[k] for k in ('train_sha', 'test_sha')):
        raise ValueError('Input data do not match the post selection')
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side='right')
    base = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
        device_map={'': 'cuda:0'}, dtype=torch.float16, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16))
    for name, module in base.named_modules():
        if 'norm' in name:
            module.to(torch.float32)
    model = PeftModel.from_pretrained(base, args.run / 'adapter_epoch_2', is_trainable=False).eval()
    causal = model.get_base_model()
    tokens = [tok.encode(c, add_special_tokens=False) for c in 'BCA']
    assert all(len(v) == 1 for v in tokens)
    weights = causal.lm_head.weight[[v[0] for v in tokens]].detach()
    report = {}
    run.atomic_json(args.output / 'metrics.json', meta)
    for name, frame in [('validation_epoch_2', val), ('test_predictions', test)]:
        probs = family.load_probabilities(args.probabilities / (name + '.npz'), frame.id).copy()
        if gate:
            by_id = {g.id.min(): g for _, g in frame.groupby('text', sort=False) if len(g) > 1}
            groups = [by_id[id_] for id_ in gate[name]]
            if len(groups) != len({g.id.min() for g in groups}):
                raise ValueError('Duplicate posts in the selection')
        else:
            groups = select_posts(frame, probs)
        calls = 0
        forwards = 0
        for i, g in enumerate(groups):
            order = tuple(range(len(g)))
            orders = list(itertools.permutations(order)) if len(g) <= 3 else [
                tuple(np.roll(order, k)) for k in range(3)] + [order[::-1]]
            aligned = []
            for start in range(0, len(orders), args.batch_size):
                chunk = orders[start:start + args.batch_size]
                packed = [pack_post(tok, g.text.iloc[0], g.claim.iloc[list(perm)].tolist())
                          for perm in chunk]
                features = [{'input_ids': ids, 'attention_mask': [1] * len(ids)} for ids, _ in packed]
                inputs = tok.pad(features, return_tensors='pt').to('cuda')
                positions = torch.tensor([slots for _, slots in packed], device='cuda')
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    outputs = causal.model(**inputs, use_cache=False).last_hidden_state
                    hidden = outputs[torch.arange(len(chunk), device='cuda')[:, None], positions]
                    logits = torch.nn.functional.linear(hidden, weights).float()
                    log_prob = logits.log_softmax(-1).cpu().numpy()
                aligned.extend(p[np.argsort(perm)] for p, perm in zip(log_prob, chunk))
                calls += len(chunk)
                forwards += 1
            original = np.log(np.clip(probs[g.index], 1e-12, 1))
            probs[g.index] = softmax(.5 * original + .5 * np.mean(aligned, axis=0), axis=1)
            if (i+1) % 15 == 0:
                print(name, i+1, '/', len(groups), flush=True)
        run.atomic_npz(args.output / (name + '.npz'), ids=frame.id.to_numpy(dtype=str), probabilities=probs)
        report[name] = {'posts': len(groups), 'rows': sum(map(len,groups)), 'calls': calls, 'forwards': forwards}
    report['seconds'] = time.monotonic()-began
    report['batch_size'] = args.batch_size
    run.atomic_json(args.output / 'post_timing.json', report)


if __name__ == '__main__':
    main()
