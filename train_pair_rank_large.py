"""Native NLI ranking: compare two separately encoded claims about the same post."""
import json
import math
import time
import gc
from pathlib import Path
import numpy as np
from scipy.special import expit
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_cosine_schedule_with_warmup
import run_large as run
import solution as sol


def native_pair_inputs(df,pairs):
    maps = {}
    for text,g in df.groupby('text',sort=False):
        entities = sorted(set(run.ENTITY_RE.findall(text+' '+' '.join(g.claim))))
        maps[text] = {entity:f'ENTITY{i+1}' for i,entity in enumerate(entities)}
    premises,claims = [],[]
    for side in [0,1]:
        for pair in pairs:
            row = pair[side]
            text = df.text.iloc[row]
            clean = lambda value:run.ENTITY_RE.sub(lambda m:maps[text][m.group()],value)
            premises.append(clean(text)); claims.append(clean(df.claim.iloc[row]))
    return premises,claims,['']*len(claims)


def train(root,data_dir=Path('.'),deadline=None):
    run.helpers.prevent_windows_sleep()
    deadline = deadline if deadline is not None else time.monotonic()+225*60
    df,test,tp,ep = run.read_data(data_dir)
    base = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    signature = {'source_sha':run.sha_file(Path(__file__)),'base':base,
                 'folds':3,'epochs':2,'seed':742,'pairs_per_batch':2,'accumulation':4,
                 'ranking_loss_weight':.8,'row_loss_weight':.2}
    guard = root/'pair_rank_manifest.json'
    if guard.exists():
        if json.loads(guard.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Incompatible native pair-ranking cache')
    else:
        run.atomic_json(guard,signature)
    assert run.sha_file(tp)==base['train_sha'] and run.sha_file(ep)==base['test_sha']
    for source,expected in base['sources'].items():
        assert run.sha_file(Path(source))==expected
    def log(s):
        print(s,flush=True)
        with (root/'pair_rank.log').open('a',encoding='utf-8') as f:
            f.write(s+'\n')
    _,_,groups,*_ = sol.extract_all_features(df)
    _,_,test_groups,*_ = sol.extract_all_features(test)
    pairs,test_pairs = sol.get_candidate_sc_pairs(groups),sol.get_candidate_sc_pairs(test_groups)
    y = df.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    valid = np.array([{y[u],y[v]}=={0,2} for u,v,*_ in pairs])
    target = np.array([int(y[u]==2) for u,v,*_ in pairs])
    unique = df.text.unique().copy(); np.random.RandomState(742).shuffle(unique)
    mapping = {text:i%3 for i,text in enumerate(unique)}
    folds = np.array([mapping[df.text.iloc[u]] for u,v,*_ in pairs])
    tokenizer = AutoTokenizer.from_pretrained(base['model_dir'],local_files_only=True)
    enc,stats = run.encode_inputs(tokenizer,native_pair_inputs(df,pairs),512)
    te,test_stats = run.encode_inputs(tokenizer,native_pair_inputs(test,test_pairs),512)
    mapping = json.loads((Path(base['model_dir'])/'vocab_map.json').read_text(encoding='utf-8'))
    lookup = {old:new for new,old in enumerate(mapping['active_ids'])}
    assert all(lookup[i]==i for i in range(4))
    for encoding in [enc,te]:
        encoding['input_ids'] = [[lookup[i] for i in ids] for ids in encoding['input_ids']]
    run.atomic_json(root/'pair_rank_input_lengths.json',{'train':stats,'test':test_stats})
    collator = DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
    pair_ids = np.array([[df.id.iloc[u],df.id.iloc[v]] for u,v,*_ in pairs],dtype=str)
    test_ids = np.array([[test.id.iloc[u],test.id.iloc[v]] for u,v,*_ in test_pairs],dtype=str)
    oof = np.empty(len(pairs)); test_predictions = []

    def scores(model,encoding,indices):
        indices = np.asarray(indices)
        order = np.argsort([len(encoding['input_ids'][i]) for i in indices],kind='stable')
        loader = DataLoader(run.Encoded(encoding,indices[order]),batch_size=8,collate_fn=collator)
        output = []
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                with torch.autocast('cuda',dtype=torch.float16):
                    logits = model(**{k:v.to('cuda') for k,v in batch.items()}).logits
                output.append((logits[:,2].float()-logits[:,0].float()).cpu().numpy())
        result = np.empty(len(indices),dtype=np.float32)
        result[order] = np.concatenate(output)
        return result

    for f in range(3):
        val = np.where(folds==f)[0]
        path = root/f'pair_rank_fold_{f}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as ck:
                np.testing.assert_array_equal(ck['val_pair_ids'],pair_ids[val])
                np.testing.assert_array_equal(ck['test_pair_ids'],test_ids)
                oof[val] = ck['val_probs']; test_predictions.append(ck['test_probs'])
            continue
        began = time.monotonic(); run.seed_everything(742+f)
        model = AutoModelForSequenceClassification.from_pretrained(base['model_dir'],local_files_only=True,attn_implementation='eager').float()
        run.helpers.align_pretrained_nli_head(model)
        model.to('cuda')
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        optimizer = torch.optim.AdamW(run.helpers.get_grouping_optimizer_params(
            model,base_lr=2e-5,head_lr=6e-5),eps=1e-6,foreach=False)
        selected = np.where(valid & (folds!=f))[0]
        assert not set(folds[selected]) & {f}
        lengths = np.array([max(len(enc['input_ids'][i]),len(enc['input_ids'][i+len(pairs)])) for i in selected])
        steps = math.ceil(math.ceil(len(selected)/2)/4)*2
        scheduler = get_cosine_schedule_with_warmup(optimizer,int(.08*steps),steps)
        scaler = torch.amp.GradScaler('cuda')
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.02)
        last_log = time.monotonic()
        for epoch in range(2):
            model.train(); optimizer.zero_grad(set_to_none=True)
            batches = run.helpers.make_bucketed_batches(lengths,2,74200+f*10+epoch)
            loss_sum = 0.
            for step,positions in enumerate(batches):
                if time.monotonic()>deadline:
                    raise TimeoutError('Whole-solution time budget exceeded during native pair ranking')
                indices = selected[positions]
                rows = np.concatenate([indices,indices+len(pairs)])
                batch = collator([{k:values[int(i)] for k,values in enc.items()} for i in rows])
                truth = torch.tensor(target[indices],dtype=torch.long,device='cuda')
                n = len(indices)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits = model(**{k:v.to('cuda') for k,v in batch.items()}).logits.float()
                    delta = (logits[:n,2]-logits[:n,0])-(logits[n:,2]-logits[n:,0])
                    rank_logits = torch.stack([-.5*delta,.5*delta],dim=1)
                    row_truth = torch.cat([2*truth,2*(1-truth)])
                    raw_loss = .8*loss_fn(rank_logits,truth)+.2*loss_fn(logits,row_truth)
                    loss = raw_loss/min(4,len(batches)-(step//4)*4)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite native pair ranking loss')
                loss_sum += float(raw_loss.detach())
                scaler.scale(loss).backward()
                if (step+1)%4==0 or step+1==len(batches):
                    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer); scaler.update()
                    if scaler.get_scale()>=previous_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if time.monotonic()-last_log>30 or step==0:
                    log(f'rank fold {f} epoch {epoch+1}/2 batch {step+1}/{len(batches)} loss {loss_sum/(step+1):.4f}')
                    last_log = time.monotonic()
        delta_val = scores(model,enc,val)-scores(model,enc,val+len(pairs))
        delta_test = scores(model,te,np.arange(len(test_pairs)))-scores(model,te,np.arange(len(test_pairs))+len(test_pairs))
        vp,tp = expit(delta_val),expit(delta_test)
        assert np.isfinite(vp).all() and np.isfinite(tp).all()
        oof[val] = vp; test_predictions.append(tp)
        accuracy = float(((vp[valid[val]]>.5)==target[val][valid[val]]).mean())
        run.atomic_npz(path,val_probs=vp,test_probs=tp,val_pair_ids=pair_ids[val],test_pair_ids=test_ids,
                       val_delta=delta_val,test_delta=delta_test)
        run.atomic_json(root/f'pair_rank_fold_{f}_metrics.json',{'seconds':time.monotonic()-began,'sc_accuracy':accuracy})
        log(f'rank fold {f}: S/C accuracy={accuracy:.6f}; {time.monotonic()-began:.0f}s')
        del model,optimizer,scaler,scheduler,logits,delta,rank_logits,row_truth,raw_loss,loss,batch,truth
        gc.collect(); torch.cuda.empty_cache()
    prediction = np.mean(test_predictions,axis=0)
    run.atomic_npz(root/'pair_rank_predictions.npz',oof=oof,test=prediction,
        pairs=np.array([p[:2] for p in pairs]),test_pairs=np.array([p[:2] for p in test_pairs]),pair_folds=folds,
        train_ids=df.id.to_numpy(dtype=str),test_ids=test.id.to_numpy(dtype=str))
    run.atomic_json(root/'pair_rank_report.json',{'sc_accuracy':float(((oof[valid]>.5)==target[valid]).mean()),
                   'eligible_pairs':int(valid.sum()),'all_pairs':len(pairs),'folds':3,'epochs':2})
    def dictionary(p,ps):
        result = {}
        for (u,v,*_),prob in zip(p,ps):
            result[u,v] = float(prob); result[v,u] = float(1-prob)
        return result
    return dictionary(pairs,oof),dictionary(test_pairs,prediction)
