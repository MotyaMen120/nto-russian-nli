"""Launch the solver while rejecting socket connections (including model downloads)."""
from pathlib import Path
import runpy
import socket
import sys
import time
import json
import argparse


def deny_network(*args, **kwargs):
    raise RuntimeError('Network connections are disabled for this offline solution')


socket.socket.connect = deny_network
socket.socket.connect_ex = deny_network
socket.create_connection = deny_network

if __name__ == '__main__':
    if '--help' in sys.argv or '-h' in sys.argv:
        runpy.run_path(str(Path(__file__).with_name('run_solution.py')),run_name='__main__')
    validate_ensemble = '--validate-ensemble' in sys.argv
    sys.argv = [a for a in sys.argv if a!='--validate-ensemble']
    whole_run_started = time.monotonic()
    whole_run_deadline = whole_run_started+238*60
    root = Path(__file__).resolve().parent
    if not validate_ensemble and (root/'recipe.json').exists():
        recipe = json.loads((root/'recipe.json').read_text(encoding='utf-8'))
        training_parser = argparse.ArgumentParser(add_help=False)
        for key,value in recipe['training'].items():
            flag = '--'+key.replace('_','-')
            if isinstance(value,bool):
                training_parser.add_argument(flag,action='store_true')
            else:
                training_parser.add_argument(flag,type=type(value))
            if not any(a==flag or a.startswith(flag+'=') for a in sys.argv[1:]):
                sys.argv.extend([flag] if isinstance(value,bool) and value else
                                [] if isinstance(value,bool) else [flag,str(value)])
        actual,_ = training_parser.parse_known_args()
        for key,value in recipe['training'].items():
            if getattr(actual,key)!=value:
                raise ValueError(f'Frozen recipe requires --{key.replace("_","-")} {value}; '
                                 'use --validate-ensemble for a new experiment')
    if (root/'packed_model'/'packing.json').exists() and not any(
            a=='--model-dir' or a.startswith('--model-dir=') for a in sys.argv[1:]):
        from pack_pretrained import restore
        model_dir = restore(root/'packed_model',root/'restored_model')
        sys.argv.extend(['--model-dir',str(model_dir)])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output',type=Path,default=Path('final_run'))
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke-steps',type=int,default=0)
    options,_ = parser.parse_known_args()
    if not validate_ensemble and (root/'recipe.json').exists():
        from run_solution import read_data,sha_file
        for name,expected in recipe['sources'].items():
            if sha_file(root/name)!=expected:
                raise ValueError(f'Frozen recipe source mismatch: {name}')
        _,_,train_path,_ = read_data(options.data_dir)
        if sha_file(train_path)!=recipe['train_sha']:
            raise ValueError('Frozen recipe train.csv checksum mismatch')
        if options.model_dir is None or sha_file(options.model_dir/'model.safetensors')!=recipe['model_sha']:
            raise ValueError('Frozen recipe pretrained model mismatch; use the bundled packed_model assets')
    cached_neural_folds = sum((options.output/f'fold_{i}.npz').exists() for i in range(5))
    runpy.run_path(str(Path(__file__).with_name('run_solution.py')), run_name='__main__')
    if not options.prepare_only and not options.smoke_steps and (options.output/'report.json').exists():
        from finalize_solution import finalize
        finalize(options.output,options.data_dir,whole_run_deadline,use_recipe=not validate_ensemble)
    timing = {'seconds_this_invocation':time.monotonic()-whole_run_started,
              'cached_neural_folds_at_start':cached_neural_folds,
              'mode':'prepare' if options.prepare_only else 'smoke' if options.smoke_steps else 'solution',
              'final_submission_exists':(options.output/'submission_final.csv').exists()}
    (options.output/'timing_complete.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
