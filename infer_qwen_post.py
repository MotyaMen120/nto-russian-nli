"""Run full-post TTA from a completed training checkpoint with a smaller batch."""

import argparse
import json
from pathlib import Path
import socket
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import run_solution as run
from train_qwen_post import collect_posts, infer, pack, permutations, deny


def predict(args):
    socket.socket.connect = socket.create_connection = deny
    run.helpers.prevent_windows_sleep()
    run.seed_everything(2027)
    torch.use_deterministic_algorithms(True)
    began = time.monotonic()
    train, test, tr, te = run.read_data(args.data_dir)
    validation = train.loc[run.group_folds(train, 2027)==0].reset_index(drop=True)
    metadata = json.loads((args.checkpoint/'progress.json').read_text(encoding='utf-8'))
    records = [record for record in metadata['epochs'] if record['epoch'] <= args.epoch]
    if not records or records[-1]['epoch'] != args.epoch or metadata['train_rows'] != len(train)-len(validation):
        raise ValueError('Expected a completed post classifier checkpoint for this split')
    signatures = {'train_sha': run.sha_file(tr), 'test_sha': run.sha_file(te)}
    if any(metadata.get(k) != v for k, v in signatures.items()):
        raise ValueError('Checkpoint data signatures do not match the provided train/test files')
    previous_seconds = 0.
    if args.test_only:
        saved = json.loads((args.output/'metrics.json').read_text(encoding='utf-8'))
        expected = {**signatures, 'epochs': records, 'batch_size': args.batch_size,
                    'tta': not args.canonical, 'validation_only': True}
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError('Resume test inference from matching validation predictions')
        if not (args.output/f'validation_epoch_{args.epoch}.npz').is_file():
            raise FileNotFoundError('Validation probabilities are missing')
        previous_seconds = saved['inference_seconds']
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    markers = [tok.encode(f'\n{i}:', add_special_tokens=False) for i in range(1,7)]
    tokens = [tok.encode(c, add_special_tokens=False) for c in 'BCA']
    if any(len(ids)!=1 for ids in tokens):
        raise ValueError('Expected single-token labels')
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, device_map={'': 'cuda:0'}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    for name, module in base.named_modules():
        if 'norm' in name:
            module.to(torch.float32)
    model = PeftModel.from_pretrained(base, args.checkpoint/f'adapter_epoch_{args.epoch}', is_trainable=False)
    head = base.lm_head.weight[[ids[0] for ids in tokens]].detach()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = [] if args.test_only else [(f'validation_epoch_{args.epoch}', validation)]
    if not args.validation_only:
        splits.append(('test_predictions', test))
    for name, frame in splits:
        examples = [pack(tok, post, order, markers) for post in collect_posts(frame)
                    for order in permutations(len(post[2]), tta=not args.canonical)]
        print(f'{name}: {len(examples)} prompts', flush=True)
        probabilities = infer(model, base.model, head, tok, examples, len(frame), args.batch_size)
        run.atomic_npz(args.output/(name+'.npz'), ids=frame.id.to_numpy(dtype=str),
                       probabilities=probabilities)
    run.atomic_json(args.output/'metrics.json', {
        **signatures, 'epochs': records,
        'inference_seconds': previous_seconds + time.monotonic()-began, 'batch_size': args.batch_size,
        'tta': not args.canonical, 'validation_only': args.validation_only,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    for name in ('model-dir', 'checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--batch-size', type=int, choices=[1,2,3,4], default=2)
    parser.add_argument('--epoch', type=int, choices=[1,2], default=2)
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument('--validation-only', action='store_true')
    splits.add_argument('--test-only', action='store_true')
    parser.add_argument('--canonical', action='store_true', help='Evaluate one order per post')
    predict(parser.parse_args())
