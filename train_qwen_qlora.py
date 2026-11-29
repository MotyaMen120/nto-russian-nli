"""Offline QLoRA NLI training with a next-letter classification loss.

Only supplied labels are used. A post is confined to one split. No input is truncated.
"""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,json,time,socket,gc
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,get_cosine_schedule_with_warmup
from peft import LoraConfig,get_peft_model
from sklearn.metrics import f1_score
import run_solution as r

def deny(*a,**k):raise RuntimeError('Network disabled')
socket.socket.connect=deny
socket.create_connection=deny

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen__Qwen2.5-7B-Instruct')
    p.add_argument('--output',type=Path,default=Path('qwen_qlora'))
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--budget-minutes',type=float,default=225.)
    p.add_argument('--skip-epoch-eval',action='store_true',
        help='Save adapters and defer holdout predictions to infer_family_adapter.py')
    a=p.parse_args();a.output.mkdir(exist_ok=True)
    r.helpers.prevent_windows_sleep();r.seed_everything(2027)
    df,test,train_path,test_path=r.read_data(Path('.'))
    folds=r.group_folds(df,2027);train_idx=np.where(folds!=0)[0];val_idx=np.where(folds==0)[0]
    assert not set(df.text.iloc[train_idx]) & set(df.text.iloc[val_idx])
    model_path=Path('models_cache')/a.model
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True,padding_side='left')
    system=('Проверь утверждение только по тексту. A — supported: подтверждены все существенные части. '
        'B — contradicted: текст явно указывает другую дату, число, место, участника или противоположное действие. '
        'C — not_stated: сведений недостаточно; причина или дополнительная подробность не указана. '
        'Отсутствие сведений не означает противоречие. Ответь одной буквой A, B или C.')
    def encode(frame):
        prompts=[]
        for row in frame.itertuples():
            entities=list(dict.fromkeys(r.ENTITY_RE.findall(row.text+' '+row.claim)))
            mapping={s:f'ENTITY{i+1}' for i,s in enumerate(entities)}
            clean=lambda s:r.ENTITY_RE.sub(lambda m:mapping[m.group()],s)
            prompts.append(tok.apply_chat_template([{'role':'system','content':system},
                {'role':'user','content':f'Текст:\n{clean(row.text)}\nУтверждение:\n{clean(row.claim)}'}],tokenize=False,add_generation_prompt=True))
        enc=tok(prompts,truncation=False)
        print('Encoded lengths:',np.quantile([len(v) for v in enc['input_ids']],[.5,.9,1]).tolist(),flush=True)
        return enc
    enc=encode(df)
    if max(map(len,enc['input_ids']))>1536:raise ValueError('Input exceeds measured memory budget; no silent truncation')
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,device_map={'':'cuda:0'},dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True))
    # Keep the large frozen embedding/output matrices FP16; cast normalizations only.
    for parameter in model.parameters():parameter.requires_grad=False
    for name,module in model.named_modules():
        if 'norm' in name:module.to(torch.float32)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM',bias='none'))
    model.print_trainable_parameters()
    letters=[tok.encode(s,add_special_tokens=False) for s in ['B','C','A']]
    assert all(len(v)==1 for v in letters)
    token_ids=[v[0] for v in letters]
    y=df.label.map(dict(zip(r.LABELS,range(3)))).to_numpy()
    optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4,weight_decay=.01,foreach=False)
    accumulation=8
    total_updates=int(np.ceil(len(train_idx)/accumulation))*a.epochs
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,int(total_updates*.05)),total_updates)
    scaler=torch.amp.GradScaler('cuda')
    def batch(indices):
        return tok.pad([{k:enc[k][i] for k in enc} for i in indices],return_tensors='pt').to('cuda')
    def predict(indices):
        model.eval();out=[]
        with torch.inference_mode():
            for i in indices:
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=model(**batch([i]),use_cache=False,logits_to_keep=1).logits[:,-1,token_ids].float()
                out.append(logits.softmax(-1).cpu().numpy()[0])
        return np.array(out)
    metrics=[];start=time.monotonic();deadline=start+a.budget_minutes*60
    for epoch in range(a.epochs):
        model.train();optimizer.zero_grad(set_to_none=True)
        order=train_idx.copy();np.random.RandomState(2027+epoch).shuffle(order)
        if a.smoke_steps:order=order[:a.smoke_steps]
        for step,i in enumerate(order):
            if time.monotonic()>deadline:
                model.save_pretrained(a.output/'adapter_interrupted',safe_serialization=True)
                raise TimeoutError('Runtime budget exceeded; adapter preserved, no final submission produced')
            size=min(accumulation,len(order)-(step//accumulation)*accumulation)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(**batch([i]),use_cache=False,logits_to_keep=1).logits[:,-1,token_ids].float()
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor([y[i]],device='cuda'))/size
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            if (step+1)%accumulation==0 or step+1==len(order):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.)
                scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
                if scaler.get_scale()>=scale:scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step%25==0:print(f'epoch {epoch+1} step {step+1}/{len(order)} loss {float(loss.detach())*size:.4f} elapsed {time.monotonic()-start:.0f}s GPU {torch.cuda.max_memory_allocated()/2**30:.2f}GB',flush=True)
            if not a.smoke_steps and (step+1)%500==0:
                model.save_pretrained(a.output/'adapter_latest',safe_serialization=True)
                r.atomic_json(a.output/'progress.json',{'epoch':epoch+1,'step':step+1,'seconds':time.monotonic()-start})
        if not a.smoke_steps:
            model.save_pretrained(a.output/f'adapter_epoch_{epoch+1}',safe_serialization=True)
        if a.skip_epoch_eval and not a.smoke_steps:
            metrics.append({'epoch':epoch+1,'seconds':time.monotonic()-start,
                            'validation':'deferred to adapter inference'})
        else:
            indices=val_idx[:24] if a.smoke_steps else val_idx
            probs=predict(indices)
            score=float(f1_score(y[indices],probs.argmax(1),average='macro'))
            metrics.append({'epoch':epoch+1,'f1':score,'seconds':time.monotonic()-start})
            if not a.smoke_steps:
                r.atomic_npz(a.output/f'validation_epoch_{epoch+1}.npz',
                    probabilities=probs,ids=df.id.to_numpy(dtype=str)[indices])
        print(metrics[-1],flush=True)
        if a.smoke_steps:break
        r.atomic_json(a.output/'metrics.json',{'epochs':metrics,'model':a.model,'train_sha':r.sha_file(train_path),'source_sha':r.sha_file(Path(__file__)),'validation':'Single post-grouped holdout, seed 2027; no public-test labels.'})
    changed=any('lora_B' in n and bool(torch.any(v.detach()!=0)) for n,v in model.named_parameters())
    if not changed:raise RuntimeError('Adapter parameters did not update')
    if a.smoke_steps:r.atomic_json(a.output/'smoke.json',{'adapter_updated':changed,'seconds':time.monotonic()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'metrics':metrics})

if __name__=='__main__':main()
