"""Wait for the authorized QLoRA training, then predict offline from its saved adapter."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,json,time,sys,socket
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('qwen_qlora_7b'))
    a=p.parse_args();deadline=time.monotonic()+4*3600
    while True:
        if (a.run/'metrics.json').exists():
            metrics=json.loads((a.run/'metrics.json').read_text(encoding='utf-8'))
            if len(metrics['epochs'])==2:break
        if time.monotonic()>deadline:raise TimeoutError('Training did not complete; no prediction CSV generated')
        time.sleep(20)
    time.sleep(10)
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import PeftModel
    import run_solution as r
    from train_qwen_qlora import deny
    socket.socket.connect=deny;socket.create_connection=deny
    r.helpers.prevent_windows_sleep();r.seed_everything(2027)
    _,test,_,_=r.read_data(Path('.'))
    path=Path('models_cache')/metrics['model']
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    base=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,device_map={'':'cuda:0'},dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True))
    model=PeftModel.from_pretrained(base,a.run/'adapter_epoch_2',is_trainable=False).eval()
    system=('Проверь утверждение только по тексту. A — supported: подтверждены все существенные части. '
        'B — contradicted: текст явно указывает другую дату, число, место, участника или противоположное действие. '
        'C — not_stated: сведений недостаточно; причина или дополнительная подробность не указана. '
        'Отсутствие сведений не означает противоречие. Ответь одной буквой A, B или C.')
    tokens=[tok.encode(s,add_special_tokens=False) for s in ['B','C','A']]
    assert all(len(v)==1 for v in tokens)
    probs=[];start=time.monotonic()
    for i,row in enumerate(test.itertuples()):
        entities=list(dict.fromkeys(r.ENTITY_RE.findall(row.text+' '+row.claim)))
        mapping={s:f'ENTITY{k+1}' for k,s in enumerate(entities)}
        clean=lambda s:r.ENTITY_RE.sub(lambda m:mapping[m.group()],s)
        prompt=tok.apply_chat_template([{'role':'system','content':system},
            {'role':'user','content':f'Текст:\n{clean(row.text)}\nУтверждение:\n{clean(row.claim)}'}],tokenize=False,add_generation_prompt=True)
        batch=tok(prompt,return_tensors='pt',truncation=False).to('cuda')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,[v[0] for v in tokens]].float()
        probs.append(logits.softmax(-1).cpu().numpy()[0])
        if i%50==0:print(f'Test {i+1}/{len(test)} elapsed {time.monotonic()-start:.0f}s',flush=True)
    probs=np.array(probs)
    r.atomic_npz(a.run/'test_predictions.npz',probabilities=probs,ids=test.id.to_numpy(dtype=str))
    submission=pd.DataFrame({'id':test.id,'label':np.array(r.LABELS)[probs.argmax(1)]})
    r.validate_submission(submission,test)
    submission.to_csv(a.run/'submission_qwen_candidate.csv',index=False)
    r.atomic_json(a.run/'complete.json',{'complete':True,'rows':len(test),'epoch':2,
        'holdout_f1':metrics['epochs'][-1]['f1'],'public_score':None,
        'note':'Experimental single-split QLoRA candidate. The older submissions are preserved. Pretrained model weights are required separately.'})
    print('Qwen candidate complete. See metrics.json; official leaderboard score remains unknown.',flush=True)

if __name__=='__main__':main()
