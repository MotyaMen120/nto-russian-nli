"""Reproducible offline NLI training, grouped OOF validation and prediction.

py -3.12 run_solution.py --output final_run
Inputs: train.csv/test.csv (or train (2).csv/test (2).csv), local pretrained model.
No old predictions or pseudo-labels are used. Completed folds can be resumed.
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_cosine_schedule_with_warmup)
import solution as sol
import train_transformer_nli_v2 as helpers

LABELS = ['contradicted', 'not_stated', 'supported']
ENTITY_RE = re.compile(r'⟦e:[a-zA-Z0-9]+⟧')
MODEL = 'MoritzLaurer__mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def atomic_npz(path, **arrays):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def read_data(data_dir):
    for train_name, test_name in [('train.csv', 'test.csv'), ('train (2).csv', 'test (2).csv')]:
        tp, ep = data_dir/train_name, data_dir/test_name
        if tp.exists() and ep.exists():
            train, test = pd.read_csv(tp), pd.read_csv(ep)
            break
    else:
        raise FileNotFoundError('train.csv/test.csv were not found')
    for df, cols in [(train, ['id','text','claim','label']), (test, ['id','text','claim'])]:
        if set(df.columns) != set(cols) or df[cols].isna().any().any():
            raise ValueError('Unexpected columns or missing values')
        if not df.id.is_unique or not all(isinstance(v,str) for c in cols for v in df[c]):
            raise ValueError('Expected unique IDs and string fields')
    if not train.label.isin(LABELS).all():
        raise ValueError('Unknown label')
    if set(train.text) & set(test.text):
        raise ValueError('Train and test posts overlap')
    return train, test, tp, ep


def group_folds(df, seed=42):
    unique = df.text.unique().copy()
    np.random.RandomState(seed).shuffle(unique)
    mapping = {t:i % 3 for i,t in enumerate(unique)}
    return df.text.map(mapping).to_numpy()


def compact_inputs(df, groups):
    premises, targets, extras = ['']*len(df), ['']*len(df), ['']*len(df)
    for idxs, clusters, similarities in groups:
        original = str(df.text.iloc[idxs[0]])
        # One consistent mapping for the entire post, independent of its labels.
        all_text = original + ' ' + ' '.join(df.claim.iloc[idxs])
        entities = sorted(set(ENTITY_RE.findall(all_text)))
        entity_map = {e:f'ENTITY{i+1}' for i,e in enumerate(entities)}
        clean = lambda s: ENTITY_RE.sub(lambda m: entity_map[m.group()], s)
        text = clean(original)
        for cluster in clusters:
            top_pair,hub = set(),None
            if len(cluster)==3:
                _,u,v = max((similarities[a,b],a,b) for a in cluster for b in cluster if a<b)
                top_pair = {u,v}
                hub = max(cluster,key=lambda a:(sum(similarities[a,b] for b in cluster if b!=a),a))
            for i in cluster:
                row = idxs[i]
                claim = str(df.claim.iloc[row])
                premises[row], targets[row] = text, clean(claim)
                others = [j for j in cluster if j != i]
                if others:
                    j = max(others, key=lambda j: similarities[i,j])
                    sibling = str(df.claim.iloc[idxs[j]])
                    di, dj = helpers.extract_raw_word_diff(clean(claim), clean(sibling))
                    extras[row] = f'\nБлизкое утверждение: {clean(sibling)}\nОтличие: «{di}» / «{dj}».'
                    if len(cluster)==3:
                        role = 'центральный вариант' if i==hub else ('близкая пара' if i in top_pair else 'расширенный вариант')
                        third = next(k for k in cluster if k not in [i,j])
                        extras[row] += f'\nСтруктура: тройка, {role}.\nТретье утверждение: {clean(str(df.claim.iloc[idxs[third]]))}'
    assert all(premises) and all(targets)
    return premises, targets, extras


def encode_inputs(tokenizer, inputs, max_length):
    premises, targets, extras = inputs
    hypotheses = [c+e for c,e in zip(targets, extras)]
    enc = tokenizer(premises, hypotheses, truncation=False, verbose=False)
    over = [i for i,v in enumerate(enc['input_ids']) if len(v)>max_length]
    # Remove optional context before removing any part of the actual post or claim.
    for i in over:
        shortened = hypotheses[i].split('\nТретье утверждение:',1)[0]
        hypotheses[i] = shortened if shortened!=hypotheses[i] else targets[i]
    if over:
        replacements = tokenizer([premises[i] for i in over], [hypotheses[i] for i in over],
                                 truncation=False)
        for k in enc:
            for pos,i in enumerate(over):
                enc[k][i] = replacements[k][pos]
    remaining = [i for i,v in enumerate(enc['input_ids']) if len(v)>max_length]
    if remaining:
        replacements = tokenizer([premises[i] for i in remaining], [targets[i] for i in remaining],truncation=False)
        for k in enc:
            for pos,i in enumerate(remaining):
                enc[k][i] = replacements[k][pos]
    remaining = [i for i,v in enumerate(enc['input_ids']) if len(v)>max_length]
    if remaining:
        # Fail explicitly: silently cutting evidence can change the correct label.
        raise ValueError(f'{len(remaining)} complete post/claim pairs exceed max_length; increase it')
    lengths = np.array(list(map(len,enc['input_ids'])))
    return enc, {'optional_context_removed':len(over), 'evidence_truncated':0,
                 'length_quantiles':np.quantile(lengths,[.5,.9,.99,1]).tolist()}


class Encoded(Dataset):
    def __init__(self, enc, indices, labels=None):
        self.enc, self.indices, self.labels = enc, np.asarray(indices), labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])
        item = {k:v[row] for k,v in self.enc.items()}
        if self.labels is not None:
            item['labels'] = int(self.labels[row])
        return item


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def predict(model, enc, indices, collator, batch_size, dtype):
    indices = np.asarray(indices)
    order = np.argsort([len(enc['input_ids'][i]) for i in indices], kind='stable')
    loader = DataLoader(Encoded(enc, indices[order]), batch_size=batch_size,
                        shuffle=False, collate_fn=collator, num_workers=0)
    probabilities = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast('cuda',dtype=dtype):
                logits = model(**{k:v.to('cuda') for k,v in batch.items()}).logits
            probabilities.append(logits.float().softmax(-1).cpu().numpy())
    result = np.empty((len(indices),3),dtype=np.float32)
    result[order] = np.vstack(probabilities)
    return result


def train_fold(args, fold, enc, test_enc, y, folds, tokenizer, log, deadline):
    seed_everything(args.seed+fold)
    train_idx, val_idx = np.where(folds!=fold)[0], np.where(folds==fold)[0]
    if args.smoke_steps:
        val_idx = val_idx[:24]
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True, num_labels=3, attn_implementation='eager').float()
    helpers.align_pretrained_nli_head(model)
    model.to('cuda')
    last_head = next(m for m in reversed(list(model.modules())) if isinstance(m, torch.nn.Linear) and m.out_features==3)
    initial_head = last_head.weight.detach().cpu().clone() if args.smoke_steps else None
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if args.precision=='bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('This GPU does not support bfloat16; use --precision fp16')
    dtype = torch.bfloat16 if args.precision=='bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=dtype==torch.float16)
    optimizer = torch.optim.AdamW(helpers.get_grouping_optimizer_params(
        model, base_lr=args.lr, head_lr=3*args.lr), eps=1e-6, foreach=False)
    n_batches = math.ceil(len(train_idx)/args.batch_size)
    n_updates = math.ceil(n_batches/args.accumulation)*args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(.08*n_updates), n_updates)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    lengths = np.array([len(enc['input_ids'][i]) for i in train_idx])
    dataset = Encoded(enc, train_idx, y)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.02)
    vp, tp, epochs = [], [], []
    start = time.monotonic()
    last_log = start
    for epoch in range(args.epochs):
        updates,skipped = 0,0
        model.train(); optimizer.zero_grad(set_to_none=True)
        batches = helpers.make_bucketed_batches(lengths,args.batch_size,args.seed*1000+fold*10+epoch)
        loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collator, num_workers=0)
        total_loss = 0.
        for step,batch in enumerate(loader):
            if time.monotonic()>deadline:
                raise TimeoutError('Training time budget exceeded; completed folds are preserved')
            labels = batch.pop('labels').to('cuda')
            # Correct scaling for the last, possibly incomplete accumulation group.
            group_size = min(args.accumulation, len(loader)-(step//args.accumulation)*args.accumulation)
            with torch.autocast('cuda',dtype=dtype):
                logits = model(**{k:v.to('cuda') for k,v in batch.items()}).logits
                raw_loss = loss_fn(logits.float(),labels)
                loss = raw_loss/group_size
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            total_loss += float(raw_loss.detach())
            scaler.scale(loss).backward()
            if (step+1)%args.accumulation==0 or step+1==len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scale_before = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                if scaler.get_scale()>=scale_before:
                    scheduler.step(); updates += 1
                else:
                    skipped += 1
                optimizer.zero_grad(set_to_none=True)
            now = time.monotonic()
            if now-last_log>30 or step==0:
                log(f'fold {fold} epoch {epoch+1}/{args.epochs} batch {step+1}/{len(loader)} '
                    f'loss {total_loss/(step+1):.4f} elapsed {now-start:.0f}s '
                    f'GPU {torch.cuda.max_memory_allocated()/2**30:.2f}GB')
                last_log = now
            if args.smoke_steps and step+1>=args.smoke_steps:
                break
        v = predict(model,enc,val_idx,collator,args.eval_batch_size,dtype)
        metric = float(f1_score(y[val_idx],v.argmax(1),average='macro'))
        epochs.append({'epoch':epoch+1,'loss':total_loss/(step+1),'f1':metric,
                       'optimizer_updates':updates,'skipped_updates':skipped,
                       'seconds':time.monotonic()-start})
        log(f'fold {fold} epoch {epoch+1}: validation F1={metric:.6f}')
        # Fixed last-two-epoch averaging, never fitted to validation labels.
        if epoch >= max(0,args.epochs-2) or args.smoke_steps:
            vp.append(v)
            test_indices = np.arange(min(24,len(test_enc['input_ids'])) if args.smoke_steps
                                     else len(test_enc['input_ids']))
            tp.append(predict(model,test_enc,test_indices,
                              collator,args.eval_batch_size,dtype))
        if args.smoke_steps:
            break
    if args.smoke_steps and torch.equal(initial_head,last_head.weight.detach().cpu()):
        raise RuntimeError('Smoke test produced no parameter change; increase --smoke-steps')
    result = np.mean(vp,axis=0),np.mean(tp,axis=0),val_idx,epochs
    del optimizer,scheduler,model,loader,scaler
    gc.collect(); torch.cuda.empty_cache()
    return result


def decode(probs, groups, structural, penalty):
    if penalty==0:
        return probs.argmax(1)
    return helpers.decode_post_groups_gm(probs,{},groups,structural,
        fam2_minpair_dup_pen=penalty,fam2_other_sc_dup_pen=penalty,
        fam2_other_nn_dup_pen=0.,fam2_nonmin_sc_pen=0.,fam3_dup_pen=penalty,
        hub_n_pen=0.,third_s_pen=0.,post_cap2_pen=0.,pair_weight=0.,post5_min1_pen=0.)


def finish(args, train, test, y, folds, xt, xe, gt, ge, out, log):
    oof = np.empty((len(train),3),dtype=np.float32)
    test_probs = []
    structural_oof = np.empty_like(oof); structural_test = []
    for f in range(3):
        path = out/f'fold_{f}.npz'
        if not path.exists():
            log('Incomplete run: no final submission is produced until all five folds finish')
            return
        with np.load(path) as ck:
            indices = np.where(folds==f)[0]
            assert np.array_equal(ck['val_ids'],train.id.to_numpy()[indices])
            assert np.array_equal(ck['test_ids'],test.id.to_numpy())
            oof[indices] = ck['val_probs']; test_probs.append(ck['test_probs'])
        structural_path = out/f'structural_{f}.npz'
        if structural_path.exists():
            with np.load(structural_path) as ck:
                structural_oof[indices] = ck['val_probs']; structural_test.append(ck['test_probs'])
        else:
            cat = CatBoostClassifier(iterations=650,depth=4,learning_rate=.04,l2_leaf_reg=10,
                loss_function='MultiClass',random_seed=args.seed+f,thread_count=4,
                verbose=False,allow_writing_files=False)
            # This model sees input-only features, never base OOF predictions.
            cat.fit(xt[folds!=f],y[folds!=f])
            a,b = cat.predict_proba(xt[indices]),cat.predict_proba(xe)
            structural_oof[indices] = a; structural_test.append(b)
            atomic_npz(structural_path,val_probs=a,test_probs=b)
    neural_test = np.mean(test_probs,axis=0)
    structural_test = np.mean(structural_test,axis=0)
    recipes = []
    for weight in [0.,.15,.3]:
        p = (1-weight)*oof+weight*structural_oof
        q = (1-weight)*neural_test+weight*structural_test
        for penalty in [0.,2.5,5.]:
            pred, test_pred = decode(p,gt,xt,penalty),decode(q,ge,xe,penalty)
            f1 = float(f1_score(y,pred,average='macro'))
            recipes.append((f1,weight,penalty,pred,test_pred))
            log(f'OOF neural+structural weight={weight} penalty={penalty}: {f1:.6f}')
    best = max(recipes,key=lambda r:r[0])
    final = pd.DataFrame({'id':test.id,'label':np.array(LABELS)[best[4]]})
    validate_submission(final,test)
    final.to_csv(out/'submission.csv',index=False)
    train.assign(prediction=np.array(LABELS)[best[3]],fold=folds).loc[y!=best[3]].to_csv(out/'errors.csv',index=False)
    atomic_npz(out/'predictions.npz',neural_oof=oof,neural_test=neural_test,
        structural_oof=structural_oof,structural_test=structural_test,folds=folds,
        train_ids=train.id.to_numpy(dtype=str),test_ids=test.id.to_numpy(dtype=str))
    report = {'neural_raw_f1':float(f1_score(y,oof.argmax(1),average='macro')),
        'selected':{'oof_f1':best[0],'structural_weight':best[1],'penalty':best[2]},
        'recipes':[{'f1':s,'structural_weight':w,'penalty':k} for s,w,k,_,_ in recipes],
        'classification':classification_report(y,best[3],target_names=LABELS,output_dict=True),
        'fold_f1':[float(f1_score(y[folds==f],best[3][folds==f],average='macro')) for f in range(3)],
        'validation':'Post-grouped OOF. No pseudo-labels, old caches or stacked supervised OOF features. '
                     'Nine final recipes compared on OOF; their selection can add optimism.',
        'submission_rows':len(final),'complete':True}
    atomic_json(out/'report.json',report)
    log(f'COMPLETE: {out / "submission.csv"}; OOF Macro-F1 {best[0]:.6f}')


def validate_submission(submission, test):
    if list(submission.columns)!=['id','label'] or not submission.id.is_unique:
        raise ValueError('Invalid submission columns or repeated IDs')
    if not submission.id.equals(test.id) or not submission.label.isin(LABELS).all():
        raise ValueError('Invalid submission IDs/order or labels')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--model-dir',type=Path,default=Path('restored_large'))
    parser.add_argument('--output',type=Path,default=Path('large_run'))
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(3)))
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--max-length',type=int,default=512)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--eval-batch-size',type=int,default=8)
    parser.add_argument('--accumulation',type=int,default=8)
    parser.add_argument('--lr',type=float,default=1.5e-5)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--gradient-checkpointing',action='store_true')
    parser.add_argument('--precision',choices=['fp16','bf16'],default='fp16',
                        help='FP16 is the default to match the target NVIDIA T4')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke-steps',type=int,default=0)
    parser.add_argument('--budget-minutes',type=float,default=225.)
    args = parser.parse_args()
    helpers.prevent_windows_sleep()
    if not all(f in range(3) for f in args.folds) or min(args.epochs,args.batch_size,args.accumulation)<1:
        parser.error('Invalid fold, epochs or batch configuration')
    start = time.monotonic(); deadline = start+args.budget_minutes*60
    out = args.output; out.mkdir(parents=True,exist_ok=True)
    def log(message):
        print(message,flush=True)
        with (out/'run.log').open('a',encoding='utf-8') as stream:
            stream.write(message+'\n')
    train,test,tp,ep = read_data(args.data_dir)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
              if k not in ['output','folds','prepare_only','budget_minutes']}
    config.update(train_sha=sha_file(tp),test_sha=sha_file(ep),
        sources={p:sha_file(Path(p)) for p in ['run_large.py','run_solution.py','solution.py','train_transformer_nli_v2.py']},
        model_files={p.name:sha_file(p) for p in sorted(args.model_dir.iterdir()) if p.is_file()},
        versions={'torch':torch.__version__,'numpy':np.__version__})
    if (out/'manifest.json').exists():
        if json.loads((out/'manifest.json').read_text(encoding='utf-8'))!=config:
            raise ValueError('Existing run uses different data, code or configuration. Choose a new --output directory.')
    else:
        atomic_json(out/'manifest.json',config)
    folds = group_folds(train,args.seed)
    y = train.label.map(dict(zip(LABELS,range(3)))).to_numpy()
    seed_everything(args.seed)
    xt,at,gt,*_ = sol.extract_all_features(train)
    xe,ae,ge,*_ = sol.extract_all_features(test)
    xt = np.hstack([xt,at,sol.extract_addon_v6(train,gt)])
    xe = np.hstack([xe,ae,sol.extract_addon_v6(test,ge)])
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    enc,train_lengths = encode_inputs(tokenizer,compact_inputs(train,gt),args.max_length)
    test_enc,test_lengths = encode_inputs(tokenizer,compact_inputs(test,ge),args.max_length)
    mapping = json.loads((args.model_dir/'vocab_map.json').read_text(encoding='utf-8'))
    active = mapping['active_ids']
    lookup = {old:new for new,old in enumerate(active)}
    assert all(lookup[i]==i for i in range(4)), 'Special tokens must retain their indices'
    for encoding in [enc,test_enc]:
        encoding['input_ids'] = [[lookup[i] for i in ids] for ids in encoding['input_ids']]
    atomic_json(out/'input_lengths.json',{'train':train_lengths,'test':test_lengths})
    log(f'Input lengths: {train_lengths}; test: {test_lengths}')
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for the four-hour training budget')
    log(f'GPU: {torch.cuda.get_device_name(0)}')
    for f in args.folds:
        path = out/f'fold_{f}.npz'
        if path.exists() and not args.smoke_steps:
            log(f'fold {f}: verified manifest, reusing completed fold')
            continue
        t = time.monotonic()
        vp,tp,indices,epochs = train_fold(args,f,enc,test_enc,y,folds,tokenizer,log,deadline)
        for probs in [vp,tp]:
            if not np.isfinite(probs).all() or not np.allclose(probs.sum(1),1,atol=1e-4):
                raise ValueError('Invalid probabilities')
        if args.smoke_steps:
            atomic_json(out/'smoke.json',{'complete':True,'epochs':epochs,'seconds':time.monotonic()-t})
            log('Smoke test completed; no competition submission generated')
            return
        atomic_npz(path,val_probs=vp,test_probs=tp,val_ids=train.id.to_numpy(dtype=str)[indices],
                   test_ids=test.id.to_numpy(dtype=str))
        atomic_json(out/f'fold_{f}_metrics.json',{'epochs':epochs,'seconds':time.monotonic()-t})
    finish(args,train,test,y,folds,xt,xe,gt,ge,out,log)
    atomic_json(out/'timing.json',{'seconds_this_invocation':time.monotonic()-start,
                                'gpu':torch.cuda.get_device_name(0)})


if __name__=='__main__':
    main()
