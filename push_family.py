"""Compare a paired NLI verifier and lexical evidence against Qwen family decoding."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import qwen_family as family
import run_solution as run
import solution as sol


def describe(frame):
    x, extra, groups, missing, diff, _ = sol.extract_all_features(frame[['text', 'claim']])
    matrix = np.column_stack([x, extra, sol.extract_addon_v6(frame, groups)])
    claim = [run.ENTITY_RE.sub(' ENTITY ', s) for s in frame.claim]
    docs = [f'{c} || {m} || {d}' for c, m, d in zip(claim, missing, diff)]
    return matrix, groups, docs


def fit_coefficients(posts, labels, cols):
    center = np.array([.5, .7, .7, .25, .25, .4, 0., 0.])[cols]
    truth = [np.ravel_multi_index(tuple(labels[r]), (3,)*len(r)) for r, _, _ in posts]
    selected = [(s[:,cols], o) for _, s, o in posts]
    def objective(w):
        loss, grad = 0., np.zeros(len(w))
        for (s, offset), t in zip(selected, truth):
            z = s@w + offset
            loss += logsumexp(z)-z[t]
            grad += softmax(z)@s-s[t]
        return loss/len(posts)+.025*np.sum((w-center)**2), grad/len(posts)+.05*(w-center)
    result = minimize(objective, center, jac=True, method='L-BFGS-B',
                      bounds=[(-1.,1.) if i>=6 else (.05 if i<3 else 0., 4.) for i in cols])
    if not result.success:
        raise ValueError(result.message)
    full = np.zeros(8)
    full[cols] = result.x
    return full


def row_prediction(rows, scores, offset, weights, method):
    z=scores@weights+offset
    choices=family.assignments(len(rows))
    if method=='joint':
        return choices[z.argmax()]
    posterior=softmax(z)
    mass=np.stack([posterior@(choices==c) for c in range(3)],axis=1)
    # Maximize expected number of correct rows among assignments satisfying the observed post cap.
    feasible=np.all(np.stack([(choices==c).sum(1)<=2 for c in range(3)]),axis=0)
    utility=mass[np.arange(len(rows)),choices].sum(1)
    return choices[np.argmax(np.where(feasible,utility,-np.inf))]


def predictions(posts,weights,size,method):
    output=np.full(size,-1)
    for rows,scores,offset in posts:
        output[rows]=row_prediction(rows,scores,offset,weights,method)
    if np.any(output<0):
        raise ValueError('Incomplete decoded posts')
    return output


def patterns(group, frame, numeric):
    rows, _, sim = group
    for kind,nodes in family.families(group,numeric):
        if len(nodes)==1:
            continue
        def words(i):
            return re.findall(r'\w+', frame.claim.iloc[rows[i]].casefold())
        if len(nodes)==2:
            nodes=sorted(nodes,key=lambda i:(len(words(i)),frame.claim.iloc[rows[i]]))
            short,long=map(words,nodes)
            extra=set(long)-set(short)
            gap=len(long)-len(short)
            key=(kind, min(2,gap), int(not(set(short)-set(long))), int(any(w.isdigit() for w in extra)))
        else:
            a,b,c=nodes
            key=(kind,int(sim[a,b]>.7),int(max(sim[a,c],sim[b,c])>.45),int(len(words(c))>max(len(words(a)),len(words(b)))))
        yield kind,key,nodes


def learn_patterns(groups, frame, numeric, y):
    counts={}
    for g in groups:
        for kind,key,nodes in patterns(g,frame,numeric):
            pattern=tuple(y[np.asarray(g[0])[nodes]])
            row=counts.setdefault(key,np.zeros(3**len(nodes)))
            row[np.ravel_multi_index(pattern,(3,)*len(nodes))]+=1
    return counts


def extend(posts, groups, frame, lexical, pair_ids, pair_probs, numeric, priors, counts):
    scores = {}
    for (u,v), prob in zip(pair_ids, pair_probs):
        prob = float(np.clip(prob, 1e-6, 1-1e-6))
        scores[u,v] = prob
        scores[v,u] = 1-prob
    pairs = sol.get_candidate_sc_pairs(groups)
    expected = {(frame.id.iloc[u],frame.id.iloc[v]) for u,v,*_ in pairs}
    if expected != set(map(tuple,pair_ids)):
        raise ValueError('Pair identities mismatch')
    by_row = {}
    for u,v,*_ in pairs:
        by_row.setdefault(u, []).append(v)
    augmented = []
    for (rows, matrix, offset),group in zip(posts,groups):
        choices = family.assignments(len(rows))
        position = {r:i for i,r in enumerate(rows)}
        rank = np.zeros(len(choices))
        for i,u in enumerate(rows):
            for v in by_row.get(u, []):
                j = position[v]
                p = scores[frame.id.iloc[u],frame.id.iloc[v]]
                rank[(choices[:,i]==2)&(choices[:,j]==0)] += np.log(2*p)
                rank[(choices[:,i]==0)&(choices[:,j]==2)] += np.log(2*(1-p))
        lex = np.log(np.clip(lexical[rows],1e-10,1))[np.arange(len(rows)), choices].sum(1)
        residual=np.zeros(len(choices))
        for kind,key,nodes in patterns(group,frame,numeric):
            if key in counts:
                freq=counts[key]+20*np.exp(priors[kind])
                shift=np.log(freq/freq.sum())-priors[kind]
                residual+=shift[np.ravel_multi_index(choices[:,nodes].T,(3,)*len(nodes))]
        bias0=(choices==0).sum(1)-(choices==2).sum(1)
        bias1=(choices==1).sum(1)-(choices==2).sum(1)
        augmented.append((rows, np.column_stack([matrix, rank, lex,residual,bias0,bias1]), offset))
    return augmented


RECIPES={'baseline':[0,1,2],'rank':[0,1,2,3],'lexical':[0,1,2,4],'rank_and_lexical':list(range(5)),
         'edit_patterns':[0,1,2,5],'rank_and_patterns':[0,1,2,3,5],'all':list(range(6)),
         'bias':[0,1,2,6,7],'patterns_bias':[0,1,2,5,6,7],'all_bias':list(range(8))}


def solve(data, qwen, rank_dir, out, fixed=None, decision='joint'):
    train,test,tr,te = run.read_data(data)
    meta=json.loads((qwen/'metrics.json').read_text(encoding='utf-8'))
    if meta['train_sha']!=run.sha_file(tr) or meta.get('test_sha',run.sha_file(te))!=run.sha_file(te):
        raise ValueError('Qwen data mismatch')
    use_rank=fixed is None or 3 in RECIPES[fixed]
    ranks={}
    if use_rank:
        sig=json.loads((rank_dir/'manifest.json').read_text())
        if sig['train'] != run.sha_file(tr) or sig['test'] != run.sha_file(te):
            raise ValueError('Ranking data mismatch')
        with np.load(rank_dir/'pair_rank_fold_0.npz',allow_pickle=False) as z:
            ranks={k:z[k] for k in ('val_pair_ids','val_probs','test_pair_ids','test_probs')}
    f = run.group_folds(train,2027)
    fit, val = [train.loc[m].reset_index(drop=True) for m in (f!=0,f==0)]
    y, truth = [df.label.map(sol.LABEL2ID).to_numpy() for df in (fit,val)]
    x, groups, docs = describe(fit)
    vx, vg, vd = describe(val)
    tx, tg, td = describe(test)
    cat = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04,l2_leaf_reg=10,
        random_seed=2027,thread_count=4,verbose=False,allow_writing_files=False).fit(x,y)
    text = FeatureUnion([('chars',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,max_features=40000,sublinear_tf=True)),
                         ('words',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True))])
    with threadpool_limits(limits=3):
        lex = LogisticRegression(C=2.,max_iter=400,random_state=2027).fit(text.fit_transform(docs),y)
    prior = family.learn_family_prior(groups,x,y)
    counts=learn_patterns(groups,fit,x,y)
    extended = []
    for frame, feats, group, doc, file, prefix in [
        (val,vx,vg,vd,'validation_epoch_2','val'),(test,tx,tg,td,'test_predictions','test')]:
        prob = family.load_probabilities(qwen/(file+'.npz'),frame.id)
        posts = family.prepare_posts(group,feats,prob,cat.predict_proba(feats),prior)
        if use_rank:
            ids,values=ranks[prefix+'_pair_ids'],ranks[prefix+'_probs']
        else:
            pairs=sol.get_candidate_sc_pairs(group)
            ids=np.array([[frame.id.iloc[u],frame.id.iloc[v]] for u,v,*_ in pairs])
            values=np.full(len(pairs),.5)
        extended.append(extend(posts,group,frame,lex.predict_proba(text.transform(doc)),
                               ids,values,feats,prior,counts))
    vp,tp = extended
    cal = val.text.map(family.is_calibration).to_numpy()
    cp = [post for post in vp if cal[post[0][0]]]
    fold = np.array([int.from_bytes(hashlib.sha256(('cv-rank:'+val.text.iloc[r[0]]).encode()).digest()[:4],'big')%4 for r,_,_ in cp])
    recipes = RECIPES
    losses,cv_f1 = {},{}
    for name,cols in (recipes.items() if fixed is None else []):
        held = []
        by_method={m:np.full(len(val),-1) for m in ('joint','marginal')}
        for k in range(4):
            w = fit_coefficients([p for i,p in enumerate(cp) if fold[i]!=k],truth,cols)
            for (r,s,o),split in zip(cp,fold):
                if split==k:
                    z=s@w+o
                    held.append(logsumexp(z)-z[np.ravel_multi_index(tuple(truth[r]),(3,)*len(r))])
                    for method,predictions_cv in by_method.items():
                        predictions_cv[r]=row_prediction(r,s,o,w,method)
        losses[name]=float(np.mean(held))
        for method,arr in by_method.items():
            assert (arr[cal]>=0).all()
            cv_f1[name+'/'+method]=family.metrics(truth,arr,cal)['macro_f1']
    if fixed is None:
        eligible=[k for k in cv_f1 if cv_f1[k]>=cv_f1['baseline/joint']-1e-12]
        choice=min(eligible,key=lambda k:(losses[k.split('/')[0]],-cv_f1[k],k.endswith('marginal')))
        best,decision=choice.split('/')
    else:
        best=fixed
    w=fit_coefficients(cp,truth,recipes[best])
    base_w=fit_coefficients(cp,truth,recipes['baseline'])
    base=family.predict_posts(vp,base_w,len(val))
    pred=predictions(vp,w,len(val),decision)
    answer=predictions(tp,w,len(test),decision)
    submission=pd.DataFrame({'id':test.id,'label':np.asarray(sol.LABELS)[answer]})
    run.validate_submission(submission,test)
    out.mkdir(parents=True,exist_ok=True)
    submission.to_csv(out/'submission_rank_family.csv',index=False)
    base_test=family.predict_posts(tp,base_w,len(test))
    report={'selected':best,'decision':decision,'calibration_cv_nll':losses,'calibration_cv_f1':cv_f1,
            'weights':w.tolist(),'test_changes':int((base_test!=answer).sum())}
    for key,mask in [('calibration',cal),('evaluation',~cal)]:
        report[key]={'baseline':family.metrics(truth,base,mask),'candidate':family.metrics(truth,pred,mask),
          'fixes':int(((pred==truth)&(base!=truth)&mask).sum()),'losses':int(((pred!=truth)&(base==truth)&mask).sum())}
    report['delta_interval']=family.paired_interval([r for r,_,_ in vp if not cal[r[0]]],truth,pred,base)
    run.atomic_npz(out/'audit.npz',ids=val.id.to_numpy(dtype=str),truth=truth,baseline=base,candidate=pred,calibration=cal)
    run.atomic_json(out/'report.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('.'))
    p.add_argument('--probabilities',type=Path,required=True)
    p.add_argument('--rank',type=Path,default=Path('rank'))
    p.add_argument('--fixed',choices=list(RECIPES))
    p.add_argument('--decision',choices=['joint','marginal'],default='joint')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    solve(a.data_dir,a.probabilities,a.rank,a.output,a.fixed,a.decision)
