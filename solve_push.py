"""Reproduce the selected experiment from local pretrained weights or local Qwen probabilities."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--qwen-model',type=Path,default=Path('models_cache/Qwen__Qwen2.5-7B-Instruct'))
    parser.add_argument('--probabilities',type=Path,help='Replay from a completed Qwen inference run')
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    source=Path(__file__).resolve().parent
    recipe=json.loads((source/'push_recipe.json').read_text())
    out=a.output.resolve(); data=a.data_dir.resolve(); qwen=a.qwen_model.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Choose an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
             PYTHONHASHSEED='42',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def step(name,*args):
        subprocess.run([sys.executable,'-X','utf8',str(source/name),*map(str,args)],cwd=data,
                       check=True,env=env,timeout=max(.1,4*3600+start-time.monotonic()))
    if a.probabilities:
        probs=a.probabilities.resolve()
    else:
        probs=out/'qwen'
        step('train_qwen_qlora.py','--model',qwen,'--epochs','2','--output',out/'adapter')
        step('infer_family_adapter.py','--data-dir',data,'--model-dir',qwen,'--run',out/'adapter','--output',probs)
    if recipe['needs_rank']:
        step('pack_pretrained.py','restore','--source',source/'packed_model','--output',out/'rank_model')
        step('rank_aligned.py','--model-dir',out/'rank_model','--output',out/'rank','--data-dir',data)
    step('push_family.py','--data-dir',data,'--probabilities',probs,'--rank',out/'rank','--fixed',
         recipe['selected'],'--decision',recipe['decision'],'--output',out)


if __name__=='__main__':
    main()
