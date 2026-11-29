"""Score validation posts and test posts in the same offline pass with the saved adapter."""
import argparse
import json
import os
import socket
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import run_solution as run
from train_qwen_qlora import deny

SYSTEM = ('Проверь утверждение только по тексту. A — supported: подтверждены все существенные части. '
          'B — contradicted: текст явно указывает другую дату, число, место, участника или противоположное действие. '
          'C — not_stated: сведений недостаточно; причина или дополнительная подробность не указана. '
          'Отсутствие сведений не означает противоречие. Ответь одной буквой A, B или C.')


def format_example(row, tokenizer):
    entities = dict.fromkeys(run.ENTITY_RE.findall(row.text + ' ' + row.claim))
    mapping = {entity: f'ENTITY{i+1}' for i, entity in enumerate(entities)}
    def clean(text):
        return run.ENTITY_RE.sub(lambda m: mapping[m.group()], text)
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': f'Текст:\n{clean(row.text)}\nУтверждение:\n{clean(row.claim)}'}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    socket.socket.connect = socket.create_connection = deny
    run.helpers.prevent_windows_sleep()
    run.seed_everything(2027)
    started = time.monotonic()
    train, test, train_file, test_file = run.read_data(args.data_dir)
    meta = json.loads((args.run/'metrics.json').read_text(encoding='utf-8'))
    if meta['train_sha'] != run.sha_file(train_file) or meta['epochs'][-1]['epoch'] != 2:
        raise ValueError('The saved adapter must match the two-epoch training recipe and the input train file')
    val = train.loc[run.group_folds(train, 2027) == 0, ['id', 'text', 'claim']]
    frame = pd.concat([val, test], ignore_index=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side='left')
    class_tokens = [tokenizer.encode(x, add_special_tokens=False) for x in ['B', 'C', 'A']]
    if any(len(ids) != 1 for ids in class_tokens):
        raise ValueError('Expected exactly one token for each class')
    class_ids = [ids[0] for ids in class_tokens]
    prompts = [format_example(row, tokenizer) for row in frame.itertuples()]
    encoding = tokenizer(prompts, truncation=False)
    lengths = np.asarray([len(ids) for ids in encoding['input_ids']])
    if lengths.max() > 1536:
        raise ValueError('Post and claim exceed the supported input length')
    base = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
        device_map={'': 'cuda:0'}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    for name, module in base.named_modules():
        if 'norm' in name:
            module.to(torch.float32)
    model = PeftModel.from_pretrained(base, args.run/'adapter_epoch_2', is_trainable=False).eval()
    probs = np.empty((len(frame), 3), dtype='float32')
    order = np.argsort(lengths, kind='stable')
    last_message = time.monotonic()
    for offset in range(0, len(order), 4):
        ix = order[offset:offset+4]
        batch = tokenizer.pad([{k: encoding[k][i] for k in encoding} for i in ix],
                              return_tensors='pt').to('cuda')
        positions = (batch.attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            logits = model(**batch, position_ids=positions, use_cache=False, logits_to_keep=1).logits
            probs[ix] = logits[:, -1, class_ids].float().softmax(-1).cpu().numpy()
        if time.monotonic() - last_message > 30:
            print(f'{offset+len(ix)} / {len(frame)} predictions', flush=True)
            last_message = time.monotonic()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid model output')
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    for name, part in [('validation_epoch_2', slice(0, len(val))), ('test_predictions', slice(len(val), None))]:
        run.atomic_npz(out/f'{name}.npz', probabilities=probs[part], ids=frame.id.to_numpy(dtype=str)[part])
    meta.update(test_sha=run.sha_file(test_file), validation_rows=len(val), test_rows=len(test),
                inference_seconds=time.monotonic()-started, max_tokens=int(lengths.max()),
                inference_sha=run.sha_file(Path(__file__)))
    run.atomic_json(out/'metrics.json', meta)
    print(f'Finished {len(frame)} predictions in {meta["inference_seconds"]:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
