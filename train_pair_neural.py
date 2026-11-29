"""Three-fold offline contrastive verifier for supported/contradicted claim pairs."""
import json
import math
import time
from pathlib import Path
import gc
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_cosine_schedule_with_warmup
import run_solution as run
import solution as sol


def pair_inputs(df,pairs):
    maps = {}
    for text,group in df.groupby('text',sort=False):
        entities = sorted(set(run.ENTITY_RE.findall(text+' '+' '.join(group.claim))))
        maps[text] = {entity:f'ENTITY{i+1}' for i,entity in enumerate(entities)}
    premises,targets,extras = [],[],[]
    # Forward examples first, reverse examples second: exactly paired at inference.
    for reverse in [False,True]:
        for a,b,*_ in pairs:
            u,v = (b,a) if reverse else (a,b)
            text = df.text.iloc[u]
            clean = lambda t:run.ENTITY_RE.sub(lambda m:maps[text][m.group()],t)
            first,second = clean(df.claim.iloc[u]),clean(df.claim.iloc[v])
            du,dv = run.helpers.extract_raw_word_diff(first,second)
            premises.append(clean(text))
            targets.append(f'Первое утверждение: {first}\nВторое утверждение: {second}')
            extras.append(f'\nРазличия первого и второго: «{du}» / «{dv}».')
    return premises,targets,extras


def train(root,data_dir=Path('.'),deadline=None):
    started = time.monotonic()
    deadline = deadline if deadline is not None else started+225*60
    train,test,tp,ep = run.read_data(data_dir)
    base = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    signature = {'source_sha':run.sha_file(Path(__file__)),'base':base,
                 'pair_folds':3,'pair_epochs':2,'seed':742,'batch':4,'accumulation':4}
    guard = root/'pair_neural_manifest.json'
    if guard.exists():
        if json.loads(guard.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Incompatible pair-model cache')
    else:
        run.atomic_json(guard,signature)
    assert run.sha_file(tp)==base['train_sha'] and run.sha_file(ep)==base['test_sha']
    for source,expected in base['sources'].items():
        assert run.sha_file(Path(source))==expected
    def log(s):
        print(s,flush=True)
        with (root/'pair_neural.log').open('a',encoding='utf-8') as f:
            f.write(s+'\n')
    _,_,groups,*_ = sol.extract_all_features(train)
    _,_,test_groups,*_ = sol.extract_all_features(test)
    pairs,test_pairs = sol.get_candidate_sc_pairs(groups),sol.get_candidate_sc_pairs(test_groups)
    y = train.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    valid = np.array([{y[u],y[v]}=={0,2} for u,v,*_ in pairs])
    target = np.array([int(y[u]==2) for u,v,*_ in pairs])
    labels = np.concatenate([target,1-target])
    unique = train.text.unique().copy()
    np.random.RandomState(742).shuffle(unique)
    mapping = {text:i%3 for i,text in enumerate(unique)}
    folds = np.array([mapping[train.text.iloc[u]] for u,v,*_ in pairs])
    tokenizer = AutoTokenizer.from_pretrained(base['model_dir'],local_files_only=True)
    enc,lengths_report = run.encode_inputs(tokenizer,pair_inputs(train,pairs),512)
    te,test_report = run.encode_inputs(tokenizer,pair_inputs(test,test_pairs),512)
    run.atomic_json(root/'pair_input_lengths.json',{'train':lengths_report,'test':test_report})
    collator = DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
    oof = np.empty(len(pairs)); test_predictions = []

    def infer(model,encoding,indices):
        indices = np.asarray(indices)
        order = np.argsort([len(encoding['input_ids'][i]) for i in indices],kind='stable')
        loader = DataLoader(run.Encoded(encoding,indices[order]),batch_size=8,collate_fn=collator)
        out = []
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                with torch.autocast('cuda',dtype=torch.float16):
                    logits = model(**{k:v.to('cuda') for k,v in batch.items()}).logits
                out.append(logits.float().softmax(-1)[:,1].cpu().numpy())
        probabilities = np.empty(len(indices),dtype=np.float32)
        probabilities[order] = np.concatenate(out)
        return probabilities

    pair_ids = np.array([[train.id.iloc[u],train.id.iloc[v]] for u,v,*_ in pairs],dtype=str)
    test_ids = np.array([[test.id.iloc[u],test.id.iloc[v]] for u,v,*_ in test_pairs],dtype=str)
    for f in range(3):
        val = np.where(folds==f)[0]
        path = root/f'pair_neural_fold_{f}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as ck:
                np.testing.assert_array_equal(ck['val_pair_ids'],pair_ids[val])
                np.testing.assert_array_equal(ck['test_pair_ids'],test_ids)
                oof[val] = ck['val_probs']; test_predictions.append(ck['test_probs'])
            continue
        begin = time.monotonic()
        run.seed_everything(742+f)
        model = AutoModelForSequenceClassification.from_pretrained(base['model_dir'],local_files_only=True).float()
        run.helpers.align_pretrained_nli_head(model)
        old_head = model.classifier
        new_head = torch.nn.Linear(old_head.in_features,2)
        with torch.no_grad():
            new_head.weight.copy_(old_head.weight[[0,2]])
            new_head.bias.copy_(old_head.bias[[0,2]])
        model.classifier = new_head
        model.num_labels = 2
        model.config.num_labels = 2
        model.to('cuda')
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        optimizer = torch.optim.AdamW(run.helpers.get_grouping_optimizer_params(
            model,base_lr=2e-5,head_lr=8e-5),eps=1e-6,foreach=False)
        selected = np.where(valid & (folds!=f))[0]
        indices = np.concatenate([selected,selected+len(pairs)])
        assert not set(folds[selected]) & {f}
        dataset = run.Encoded(enc,indices,labels)
        lengths = np.array([len(enc['input_ids'][i]) for i in indices])
        updates_per_epoch = math.ceil(math.ceil(len(indices)/4)/4)
        scheduler = get_cosine_schedule_with_warmup(optimizer,int(.08*updates_per_epoch*2),updates_per_epoch*2)
        scaler = torch.amp.GradScaler('cuda')
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.02)
        last_log = time.monotonic()
        for epoch in range(2):
            model.train(); optimizer.zero_grad(set_to_none=True)
            batches = run.helpers.make_bucketed_batches(lengths,4,74200+f*10+epoch)
            loader = DataLoader(dataset,batch_sampler=batches,collate_fn=collator)
            loss_sum = 0.
            for step,batch in enumerate(loader):
                if time.monotonic()>deadline:
                    raise TimeoutError('Whole-solution time budget exceeded during pair training')
                truth = batch.pop('labels').to('cuda')
                group_size = min(4,len(loader)-(step//4)*4)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits = model(**{k:v.to('cuda') for k,v in batch.items()}).logits
                    raw_loss = loss_fn(logits.float(),truth)
                    loss = raw_loss/group_size
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite pair loss')
                loss_sum += float(raw_loss.detach())
                scaler.scale(loss).backward()
                if (step+1)%4==0 or step+1==len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer); scaler.update()
                    if scaler.get_scale()>=old_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if time.monotonic()-last_log>30 or step==0:
                    log(f'pair fold {f} epoch {epoch+1}/2 batch {step+1}/{len(loader)} loss {loss_sum/(step+1):.4f}')
                    last_log = time.monotonic()
        forward = infer(model,enc,val)
        reverse = infer(model,enc,val+len(pairs))
        vp = .5*(forward+1-reverse)
        forward = infer(model,te,np.arange(len(test_pairs)))
        reverse = infer(model,te,np.arange(len(test_pairs))+len(test_pairs))
        tp = .5*(forward+1-reverse)
        assert np.isfinite(vp).all() and np.isfinite(tp).all()
        oof[val] = vp; test_predictions.append(tp)
        accuracy = float(((vp[valid[val]]>.5)==target[val][valid[val]]).mean())
        run.atomic_npz(path,val_probs=vp,test_probs=tp,val_pair_ids=pair_ids[val],test_pair_ids=test_ids)
        run.atomic_json(root/f'pair_neural_fold_{f}_metrics.json',{'seconds':time.monotonic()-begin,'sc_accuracy':accuracy})
        log(f'pair fold {f}: S/C accuracy={accuracy:.6f}; {time.monotonic()-begin:.0f}s')
        del model,optimizer,scaler,scheduler,dataset,loader,old_head,new_head,logits,raw_loss,loss,batch,truth
        gc.collect(); torch.cuda.empty_cache()
    prediction = np.mean(test_predictions,axis=0)
    run.atomic_npz(root/'pair_neural_predictions.npz',oof=oof,test=prediction,
        pairs=np.array([p[:2] for p in pairs]),test_pairs=np.array([p[:2] for p in test_pairs]),
        pair_folds=folds,train_ids=train.id.to_numpy(dtype=str),test_ids=test.id.to_numpy(dtype=str))
    run.atomic_json(root/'pair_neural_report.json',{'sc_accuracy':float(((oof[valid]>.5)==target[valid]).mean()),
                   'eligible_pairs':int(valid.sum()),'all_pairs':len(pairs),'folds':3,'epochs':2})
    def dictionary(p,ps):
        result = {}
        for (u,v,*_),prob in zip(p,ps):
            result[u,v] = float(prob); result[v,u] = float(1-prob)
        return result
    return dictionary(pairs,oof),dictionary(test_pairs,prediction)
