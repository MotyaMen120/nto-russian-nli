"""Small calibration-only experiment: one forward pass per complete post, all claim logits at once."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from peft import PeftModel
from infer_family_adapter import SYSTEM
import qwen_family as family
import run_solution as run


def pack_post(tok,text,claims):
    entities=dict.fromkeys(run.ENTITY_RE.findall(text+' '+' '.join(claims)))
    mapping={s:f'ENTITY{i+1}' for i,s in enumerate(entities)}
    def clean(s):
        return run.ENTITY_RE.sub(lambda m:mapping[m.group()],s)
    listed='\n'.join(f'{i+1}. {clean(claim)}' for i,claim in enumerate(claims))
    context=SYSTEM+'\nТекст поста:\n'+clean(text)+'\nВарианты утверждений (проверяй каждое только по посту):\n'+listed
    messages=[{'role':'system','content':context}]
    ids=[]
    slots=[]
    for i,claim in enumerate(claims):
        question=f'{i+1}. Утверждение: {clean(claim)}'
        messages.append({'role':'user','content':question})
        next_ids=tok.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True)
        assert next_ids[:len(ids)]==ids
        ids=next_ids
        slots.append(len(ids)-1)
        # Blank, label-free answer between queries. Inference sees every claim before the first slot.
        messages.append({'role':'assistant','content':''})
    return ids,slots


def main():
    run.helpers.prevent_windows_sleep();run.seed_everything(2027)
    root=Path('push99/post_probe');root.mkdir(parents=True,exist_ok=True)
    df,_,_,_=run.read_data(Path('.'))
    val=df.loc[run.group_folds(df,2027)==0].reset_index(drop=True)
    posts=[(s,g) for s,g in val.groupby('text',sort=False) if family.is_calibration(s) and len(g)>1]
    posts=sorted(posts,key=lambda t:hashlib.sha256(('pilot:'+t[0]).encode()).digest())[:36]
    path=Path('models_cache/Qwen__Qwen2.5-7B-Instruct')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,device_map={'':'cuda:0'},dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16))
    for name,m in base.named_modules():
        if 'norm' in name:m.to(torch.float32)
    model=PeftModel.from_pretrained(base,'qwen_qlora_7b/adapter_epoch_2',is_trainable=False).eval()
    causal=model.get_base_model()
    letters=[tok.encode(s,add_special_tokens=False) for s in ['B','C','A']]
    assert all(len(z)==1 for z in letters)
    weights=causal.lm_head.weight[[z[0] for z in letters]].detach()
    y=[];initial=[];pooled=[];idx=[];changes=0;calls=0;longest=0
    for j,(post,g) in enumerate(posts):
        n=len(g);orig=np.arange(n)
        orders=list(itertools.permutations(orig)) if n<=3 else [tuple(np.roll(orig,k)) for k in range(3)]+[tuple(orig[::-1])]
        aligned=[]
        for order in orders:
            ids,slots=pack_post(tok,post,g.claim.iloc[list(order)].tolist());longest=max(longest,len(ids))
            batch=torch.tensor([ids],device='cuda')
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                hidden=causal.model(input_ids=batch,use_cache=False).last_hidden_state[0,slots]
                logits=torch.nn.functional.linear(hidden,weights).float()
                result=logits.log_softmax(-1).cpu().numpy()[np.argsort(order)]
            aligned.append(result);calls+=1
        changes+=int(any(not np.array_equal(z.argmax(1),aligned[0].argmax(1)) for z in aligned[1:]))
        initial.extend(aligned[0].argmax(1));pooled.extend(np.mean(aligned,axis=0).argmax(1))
        y.extend(g.label.map(run.sol.LABEL2ID));idx.extend(g.index)
        if (j+1)%10==0:print('Posts scored',j+1,flush=True)
    raw=family.load_probabilities(Path('gemini_review/reloaded_qwen/validation_epoch_2.npz'),val.id)
    y=np.array(y);mask=np.ones(len(y),bool)
    report={'posts':len(posts),'rows':len(y),'calls':calls,'max_tokens':longest,'posts_with_order_changes':changes,
       'single_claim_checkpoint':family.metrics(y,raw[idx].argmax(1),mask),
       'post_one_order':family.metrics(y,np.array(initial),mask),'post_order_tta':family.metrics(y,np.array(pooled),mask),
       'scope':'Calibration posts only, existing row adapter, changed prompt, no new training.'}
    run.atomic_json(root/'report.json',report);print(report,flush=True)


if __name__=='__main__':main()
