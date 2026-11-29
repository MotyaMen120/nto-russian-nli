"""Independent input-only CatBoost verifier for supported/contradicted pairs."""
import argparse
import json
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier
import run_solution as run
import solution as sol


def train(root, data_dir=Path('.')):
    df,test,tp,ep = run.read_data(data_dir)
    signature = {'source_sha':run.sha_file(Path(__file__)),
        'train_sha':run.sha_file(tp),'test_sha':run.sha_file(ep),
        'sources':{p:run.sha_file(Path(p)) for p in ['run_solution.py','solution.py','train_transformer_nli_v2.py']},
        'folds':3,'seed':742,'iterations':450,'depth':4}
    guard = root/'pair_cpu_manifest.json'
    if guard.exists():
        if json.loads(guard.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Incompatible input-only pair model cache')
    else:
        run.atomic_json(guard,signature)
    def features(frame):
        a,b,g,*_ = sol.extract_all_features(frame)
        x = np.hstack([a,b,sol.extract_addon_v6(frame,g)]).astype(np.float32)
        pairs = np.array([p[:2] for p in sol.get_candidate_sc_pairs(g)],dtype=np.int64)
        u,v = x[pairs[:,0]],x[pairs[:,1]]
        return pairs,np.hstack([u,v,u-v,np.abs(u-v)]),np.hstack([v,u,v-u,np.abs(u-v)])
    pairs,x,xr = features(df)
    te,z,zr = features(test)
    y = df.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    eligible = np.array([{y[u],y[v]}=={0,2} for u,v in pairs])
    targets = (y[pairs[:,0]]==2).astype(np.int64)
    unique = df.text.unique().copy(); np.random.RandomState(742).shuffle(unique)
    mapping = {text:i%3 for i,text in enumerate(unique)}
    folds = np.array([mapping[df.text.iloc[u]] for u,v in pairs])
    ids = df.id.to_numpy(dtype=str)[pairs]
    tids = test.id.to_numpy(dtype=str)[te]
    oof = np.empty(len(pairs)); tests = []
    for f in range(3):
        vi = np.where(folds==f)[0]
        path = root/f'pair_cpu_fold_{f}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as ck:
                np.testing.assert_array_equal(ck['val_pair_ids'],ids[vi])
                np.testing.assert_array_equal(ck['test_pair_ids'],tids)
                oof[vi] = ck['val_probs']; tests.append(ck['test_probs'])
            continue
        ti = np.where(eligible & (folds!=f))[0]
        assert not set(df.text.iloc[pairs[ti,0]]) & set(df.text.iloc[pairs[vi,0]])
        model = CatBoostClassifier(iterations=450,depth=4,learning_rate=.04,l2_leaf_reg=12,
            random_seed=742+f,thread_count=3,verbose=False,allow_writing_files=False)
        model.fit(np.vstack([x[ti],xr[ti]]),np.r_[targets[ti],1-targets[ti]])
        probability = lambda a,b:.5*(model.predict_proba(a)[:,1]+1-model.predict_proba(b)[:,1])
        oof[vi] = probability(x[vi],xr[vi]); tests.append(probability(z,zr))
        run.atomic_npz(path,val_probs=oof[vi],test_probs=tests[-1],val_pair_ids=ids[vi],test_pair_ids=tids)
        mask = eligible[vi]
        print('Input-only pair fold',f,'accuracy',float(((oof[vi][mask]>.5)==targets[vi][mask]).mean()),flush=True)
    pred = np.mean(tests,axis=0)
    accuracy = float(((oof[eligible]>.5)==targets[eligible]).mean())
    run.atomic_npz(root/'pair_cpu_predictions.npz',oof=oof,test=pred,pairs=pairs,test_pairs=te,
        pair_folds=folds,train_ids=df.id.to_numpy(dtype=str),test_ids=test.id.to_numpy(dtype=str))
    run.atomic_json(root/'pair_cpu_report.json',{'sc_accuracy':accuracy,'eligible_pairs':int(eligible.sum()),
        'validation':'Three post-grouped folds; only raw input features, no learned neural predictions.'})
    print('Input-only pair accuracy:',accuracy,flush=True)
    return oof,pred


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('compact_run'))
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    args = parser.parse_args()
    train(args.run,args.data_dir)
