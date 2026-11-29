"""Compress an existing local XLM-R model after input-only vocabulary selection.

The vocabulary list comes exclusively from the supplied posts and claims, not labels.
All used original token IDs are kept, with an explicit reversible row mapping.
"""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from pack_pretrained import quantize, copy_sidecars, sha


def main():
    source = Path('models_cache/vicgalle__xlm-roberta-large-xnli-anli')
    output = Path('packed_large')
    output.mkdir(exist_ok=True)
    vocab = json.loads(Path('large_vocab_feasibility.json').read_text(encoding='utf-8'))
    ids = np.array(vocab['active_ids'], dtype=np.int64)
    assert np.array_equal(ids[:4], np.arange(4))
    arrays, metadata = {}, {}
    with safe_open(source/'model.safetensors', framework='numpy') as tensors:
        for name in tensors.keys():
            tensor = tensors.get_tensor(name)
            if name.endswith('embeddings.word_embeddings.weight'):
                tensor = tensor[ids].copy()
            if tensor.ndim >= 2 and tensor.size >= 4096:
                codes, scales = quantize(tensor)
                arrays[name+'.codes'], arrays[name+'.scales'] = codes, scales
                metadata[name] = {'shape':list(tensor.shape), 'dtype':str(tensor.dtype), 'packed':True}
            else:
                arrays[name] = tensor.copy()
                metadata[name] = {'packed':False}
            print(name, tuple(tensor.shape), flush=True)
    arrays['__metadata__'] = np.array(json.dumps(metadata))
    np.savez_compressed(output/'weights.npz', **arrays)
    copy_sidecars(source, output)
    config = json.loads((output/'config.json').read_text(encoding='utf-8'))
    config['vocab_size'] = len(ids)
    (output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    mapping = {'original_vocab_size':vocab['original_tokens'], 'active_ids':ids.tolist(),
               'selection':'All unlabeled supplied post/claim inputs; no target labels.'}
    (output/'vocab_map.json').write_text(json.dumps(mapping), encoding='utf-8')
    description = {'format':'block64-nonlinear4-v1', 'source_sha256':sha(source/'model.safetensors'),
                   'packed_sha256':sha(output/'weights.npz'), 'packed_bytes':(output/'weights.npz').stat().st_size}
    (output/'packing.json').write_text(json.dumps(description,indent=2), encoding='utf-8')
    print(description, flush=True)


if __name__ == '__main__':
    main()
