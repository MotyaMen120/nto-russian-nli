"""Use post predictions whenever either deterministic confidence gate selects the post."""

import argparse
import json
from pathlib import Path

import qwen_family as family
import run_solution as run


def combine(data_dir, margin, decoder, gate_path, output):
    train, test, tr, te = run.read_data(data_dir)
    validation = train.loc[run.group_folds(train, 2027) == 0].reset_index(drop=True)
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    meta = json.loads((margin/'metrics.json').read_text(encoding='utf-8'))
    decoder_meta = json.loads((decoder/'metrics.json').read_text(encoding='utf-8'))
    for key, expected in [('train_sha', run.sha_file(tr)), ('test_sha', run.sha_file(te))]:
        if not gate[key] == meta[key] == decoder_meta[key] == expected:
            raise ValueError(f'Mismatched prediction inputs for {key}')
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in [('validation_epoch_2', validation), ('test_predictions', test)]:
        representative = frame.groupby('text', sort=False).id.transform('min')
        selected = representative.isin(gate[name]).to_numpy()
        path = name+'.npz'
        probabilities = family.load_probabilities(margin/path, frame.id).copy()
        probabilities[selected] = family.load_probabilities(decoder/path, frame.id)[selected]
        run.atomic_npz(output/path, ids=frame.id.to_numpy(dtype=str), probabilities=probabilities)
    run.atomic_json(output/'metrics.json', meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    for name in ('margin', 'decoder', 'gate', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    combine(args.data_dir, args.margin, args.decoder, args.gate, args.output)
