"""Run offline Qwen training, adapter inference and post-level label selection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--model-dir', type=Path, default=Path('models_cache/Qwen__Qwen2.5-7B-Instruct'))
    parser.add_argument('--output', type=Path, default=Path('family_result'))
    parser.add_argument('--adapt-posts', type=int, default=0, help='Optional post training set size')
    parser.add_argument('--decoder-gate', action='store_true', help='Select posts by decoder uncertainty')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--from-adapter', type=Path, help='Reuse an already trained local adapter')
    inputs.add_argument('--from-probabilities', type=Path, help='Replay from probabilities already pooled by targeted_post_tta.py')
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    data = args.data_dir.resolve()
    model = args.model_dir.resolve()
    output = args.output.resolve()
    if not args.from_probabilities and not (model/'config.json').is_file():
        parser.error(f'Local pretrained Qwen weights are required at {model}')
    if output.exists() and any(output.iterdir()):
        parser.error(f'Use an empty output directory to keep previous results: {output}')
    output.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', PYTHONHASHSEED='42', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    start = time.monotonic()
    deadline = start + 4*3600
    timing = {}

    def step(script, *options):
        before = time.monotonic()
        command = [sys.executable, '-X', 'utf8', str(source/script), *map(str, options)]
        subprocess.run(command, check=True, cwd=data, env=env, timeout=max(.1, deadline-before))
        timing[script] = round(time.monotonic()-before, 3)

    if args.from_probabilities:
        if args.adapt_posts or args.decoder_gate:
            parser.error('The supplied probabilities already contain the selected post inference')
        mode = 'probability_replay'
        probabilities = args.from_probabilities.resolve()
    else:
        probabilities = output/'probabilities'
        if args.from_adapter:
            mode = 'adapter_replay'
            adapter = args.from_adapter.resolve()
        else:
            mode = 'cold_training'
            adapter = output/'training'
            step('train_qwen_qlora.py', '--model', model, '--epochs', 2, '--output', adapter)
        step('infer_family_adapter.py', '--data-dir', data, '--model-dir', model,
             '--run', adapter, '--output', probabilities)
        post_adapter = adapter
        if args.adapt_posts:
            post_adapter = output/'post_adapter'
            step('train_post_adapter.py', '--data-dir', data, '--model-dir', model,
                 '--row-run', adapter, '--posts', args.adapt_posts, '--output', post_adapter)
        gate_args = []
        if args.decoder_gate:
            gate = output/'gate.json'
            step('prepare_post_gate.py', '--data-dir', data, '--probabilities', probabilities,
                 '--output', gate)
            gate_args = ['--gate', gate]
        pooled = output/'pooled_probabilities'
        step('targeted_post_tta.py', '--data-dir', data, '--model-dir', model,
             '--run', post_adapter, '--probabilities', probabilities, '--output', pooled, *gate_args)
        probabilities = pooled
    step('qwen_family.py', '--data-dir', data, '--qwen-dir', probabilities, '--output', output)
    result = {'mode': mode, 'step_seconds': timing, 'wall_seconds': round(time.monotonic()-start, 3)}
    (output/'timing.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(output/'submission_qwen_family.csv')


if __name__ == '__main__':
    main()
