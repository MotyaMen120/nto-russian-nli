"""Evaluate a frozen local Qwen on supplied training posts only; no API calls."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,json,time,socket
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from sklearn.metrics import f1_score,classification_report
import run_solution as r

def denied(*a,**k):
    raise RuntimeError('Offline execution: network prohibited')
socket.socket.connect=denied
socket.create_connection=denied

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rows',type=int,default=300)
    p.add_argument('--model',default='Qwen__Qwen2.5-7B-Instruct')
    a=p.parse_args()
    r.helpers.prevent_windows_sleep();r.seed_everything(2027)
    df,_,_,_=r.read_data(Path('.'))
    posts=df.text.unique().copy();np.random.RandomState(2027).shuffle(posts)
    order={s:i for i,s in enumerate(posts)}
    df=df.assign(post_order=df.text.map(order)).sort_values('post_order',kind='stable').head(a.rows).reset_index(drop=True)
    path=Path('models_cache')/a.model
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,device_map={'':'cuda:0'},
        dtype=torch.float16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True))
    model.eval()
    codes=['B','C','A'] # Match contradicted, not_stated, supported.
    code_ids=[tok.encode(s,add_special_tokens=False) for s in codes]
    assert all(len(s)==1 for s in code_ids)
    prompts=[]
    system=('Определи, следует ли утверждение из текста. Используй только текст. '
        'A: текст подтверждает все существенные части утверждения. '
        'B: текст явно противоречит утверждению: другая дата, число, место, участник или отрицание. '
        'C: в тексте недостаточно сведений; добавленная причина, оценка или подробность не указана. '
        'Отсутствие сведений не является противоречием. Отвечай ровно одной буквой A, B или C.')
    for row in df.itertuples():
        entities=list(dict.fromkeys(r.ENTITY_RE.findall(row.text+' '+row.claim)))
        mapping={v:f'ENTITY{i+1}' for i,v in enumerate(entities)}
        clean=lambda s:r.ENTITY_RE.sub(lambda m:mapping[m.group()],s)
        prompts.append(tok.apply_chat_template([{'role':'system','content':system},
            {'role':'user','content':f'Текст:\n{clean(row.text)}\n\nУтверждение:\n{clean(row.claim)}'}],
            tokenize=False,add_generation_prompt=True))
    probabilities=[];start=time.monotonic()
    out=Path('qwen_probe');out.mkdir(exist_ok=True)
    for i in range(0,len(df),2):
        batch=tok(prompts[i:i+2],return_tensors='pt',padding=True,truncation=False).to('cuda')
        with torch.inference_mode():
            logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            probs=logits[:,[s[0] for s in code_ids]].softmax(-1).cpu().numpy()
        probabilities.extend(probs)
        if i%20==0:print(f'{i+len(probs)}/{len(df)} rows, {time.monotonic()-start:.0f}s, GPU {torch.cuda.max_memory_allocated()/2**30:.2f}GB',flush=True)
    probs=np.array(probabilities);y=df.label.map(dict(zip(r.LABELS,range(3)))).to_numpy()
    report={'rows':len(df),'model':a.model,'macro_f1':float(f1_score(y,probs.argmax(1),average='macro')),
        'seconds':time.monotonic()-start,'classification':classification_report(y,probs.argmax(1),target_names=r.LABELS,output_dict=True),
        'evaluation':'Frozen pretrained model, fixed prompt, supplied training posts only. Not official leaderboard.'}
    r.atomic_npz(out/f'probabilities_{len(df)}.npz',probabilities=probs,ids=df.id.to_numpy(dtype=str))
    r.atomic_json(out/f'report_{len(df)}.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
