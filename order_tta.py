"""Check single-claim Qwen order invariance and average the joint decoder across family orders."""
import argparse,itertools,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import logsumexp
from transformers import AutoTokenizer
from infer_family_adapter import format_example
import qwen_family as family
import run_solution as run
import solution as sol


def variants(frame,groups):
    for k in range(6):
        order=np.arange(len(frame))
        for rows,clusters,_ in groups:
            for cluster in clusters:
                src=np.array(rows)[cluster]
                choices=list(itertools.permutations(src))
                order[src]=choices[k % len(choices)]
        yield order


def experiment(frame,probs,numeric,groups,tree,prior,w,tokenizer):
    prompts=[format_example(row,tokenizer) for row in frame.itertuples()]
    totals={};initial={};changed=set(); variants_with_changed_map=0
    for k,order in enumerate(variants(frame,groups)):
        permuted=frame.iloc[order].reset_index(drop=True)
        # Byte-identical rendered prompts imply the same token IDs and position IDs.
        assert all(format_example(row,tokenizer)==prompts[original] for row,original in zip(permuted.itertuples(),order))
        x,gs=(numeric,groups) if k==0 else family.features(permuted)
        posts=family.prepare_posts(gs,x,probs[order],tree.predict_proba(x),prior)
        for rows,s,offset in posts:
            original=order[rows];canonical=np.sort(original);key=tuple(canonical)
            assignments=family.assignments(len(rows))
            ix=np.ravel_multi_index(assignments[:,np.argsort(original)].T,(3,)*len(rows))
            logp=s@w+offset
            logp-=logsumexp(logp)
            aligned=np.empty_like(logp);aligned[ix]=logp
            if k==0:
                initial[key]=aligned.copy();totals[key]=aligned.copy()
            else:
                totals[key]+=aligned
                if np.max(np.abs(initial[key]-aligned))>1e-7:changed.add(key)
                variants_with_changed_map+=int(aligned.argmax()!=initial[key].argmax())
        print('order complete',k+1,'rows',len(frame),flush=True)
    def decode(scores):
        out=np.empty(len(frame),int)
        for rows,values in scores.items():out[list(rows)]=family.assignments(len(rows))[np.argmax(values)]
        return out
    return decode(initial),decode(totals),dict(posts=len(groups),prompts_identical=True,
        posteriors_changed=len(changed),changed_post_map_across_orders=variants_with_changed_map)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('push99/order'))
    p.add_argument('--probabilities',type=Path,default=Path('gemini_review/reloaded_qwen'))
    p.add_argument('--model-dir',type=Path,default=Path('models_cache/Qwen__Qwen2.5-7B-Instruct'))
    p.add_argument('--data-dir',type=Path,default=Path('.'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    df,test,_,_=run.read_data(a.data_dir)
    f=run.group_folds(df,2027);fit,val=[df.loc[m].reset_index(drop=True) for m in [f!=0,f==0]]
    x,g=family.features(fit);y=fit.label.map(sol.LABEL2ID).to_numpy()
    tree=CatBoostClassifier(iterations=650,depth=4,learning_rate=.04,l2_leaf_reg=10,random_seed=2027,thread_count=4,verbose=False,allow_writing_files=False).fit(x,y)
    prior=family.learn_family_prior(g,x,y)
    tokenizer=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left')
    report={}
    for name,frame,file in [('validation',val,'validation_epoch_2'),('test',test,'test_predictions')]:
        matrix,groups=family.features(frame);q=family.load_probabilities(a.probabilities/(file+'.npz'),frame.id)
        if name=='validation':
            posts=family.prepare_posts(groups,matrix,q,tree.predict_proba(matrix),prior)
            gold=val.label.map(sol.LABEL2ID).to_numpy();cal=val.text.map(family.is_calibration).to_numpy()
            w=family.fit_weights([z for z in posts if cal[z[0][0]]],gold)
        before,after,stats=experiment(frame,q,matrix,groups,tree,prior,w,tokenizer)
        stats['changed_rows']=int((before!=after).sum())
        if name=='validation':
            for subset,mask in [('evaluation',~cal),('calibration',cal)]:
                stats[subset]={'before':family.metrics(gold,before,mask),'after':family.metrics(gold,after,mask)}
        else:
            result=pd.DataFrame({'id':test.id,'label':np.asarray(sol.LABELS)[after]})
            run.validate_submission(result,test);result.to_csv(a.output/'order_tta.csv',index=False)
        report[name]=stats;run.atomic_json(a.output/'report.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
