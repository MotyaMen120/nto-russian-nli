"""Independent lexical/structural linear model, fitted inside each post-grouped fold."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import run_solution as run
import solution as sol


def compute(root, data_dir=Path('.')):
    train,test,tp,ep = run.read_data(data_dir)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    signature = {'source_sha':run.sha_file(Path(__file__)),
                 'run_sources':manifest['sources'],'train_sha':run.sha_file(tp),'test_sha':run.sha_file(ep)}
    assert signature['train_sha']==manifest['train_sha'] and signature['test_sha']==manifest['test_sha']
    cache_manifest = root/'sparse_manifest.json'
    if cache_manifest.exists():
        if json.loads(cache_manifest.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Sparse cache configuration mismatch')
    else:
        run.atomic_json(cache_manifest,signature)
    y = train.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    folds = run.group_folds(train,manifest['seed'])
    a,b,gt,unmatched,diff,normalized = sol.extract_all_features(train)
    c,d,ge,test_unmatched,test_diff,test_normalized = sol.extract_all_features(test)
    x = np.hstack([a,b,sol.extract_addon_v6(train,gt)])
    z = np.hstack([c,d,sol.extract_addon_v6(test,ge)])
    clean = lambda texts: np.array([run.ENTITY_RE.sub('ENTITY',str(t)) for t in texts])
    views = [(clean(train.claim),clean(test.claim),'char_wb',(2,5),25000),
             (clean(normalized),clean(test_normalized),'word',(1,2),15000),
             (clean(unmatched),clean(test_unmatched),'word',(1,2),15000),
             (clean(diff),clean(test_diff),'char_wb',(2,5),15000)]
    oof = np.empty((len(train),3)); predictions = []
    for f in range(5):
        indices = np.where(folds==f)[0]
        path = root/f'sparse_fold_{f}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as ck:
                np.testing.assert_array_equal(ck['val_ids'],train.id.to_numpy()[indices])
                np.testing.assert_array_equal(ck['test_ids'],test.id.to_numpy())
                oof[indices] = ck['val_probs']; predictions.append(ck['test_probs'])
            continue
        fitting = np.where(folds!=f)[0]
        scaler = StandardScaler().fit(x[fitting])
        def numeric(v):
            v = np.clip(scaler.transform(v),-5,5)
            return sparse.csr_matrix(np.hstack([.25*v,.05*v*v]),dtype=np.float32)
        tx,vx,ex = [numeric(x[fitting])],[numeric(x[indices])],[numeric(z)]
        for texts,test_texts,mode,ngrams,limit in views:
            vectorizer = TfidfVectorizer(analyzer=mode,ngram_range=ngrams,max_features=limit,
                                        min_df=2,sublinear_tf=True,dtype=np.float32)
            tx.append(vectorizer.fit_transform(texts[fitting]))
            vx.append(vectorizer.transform(texts[indices]))
            ex.append(vectorizer.transform(test_texts))
        with threadpool_limits(limits=3):
            model = LogisticRegression(C=1.,solver='lbfgs',max_iter=500,tol=1e-4,
                                       random_state=manifest['seed']+f)
            model.fit(sparse.hstack(tx,format='csr'),y[fitting])
            np.testing.assert_array_equal(model.classes_,[0,1,2])
            vp = model.predict_proba(sparse.hstack(vx,format='csr'))
            tp = model.predict_proba(sparse.hstack(ex,format='csr'))
        oof[indices] = vp; predictions.append(tp)
        run.atomic_npz(path,val_probs=vp,test_probs=tp,val_ids=train.id.to_numpy(dtype=str)[indices],
                       test_ids=test.id.to_numpy(dtype=str))
        print(f'sparse fold {f}: F1={f1_score(y[indices],vp.argmax(1),average="macro"):.6f}',flush=True)
    probabilities = np.mean(predictions,axis=0)
    run.atomic_npz(root/'sparse_predictions.npz',oof=oof,test=probabilities,
        train_ids=train.id.to_numpy(dtype=str),test_ids=test.id.to_numpy(dtype=str))
    run.atomic_json(root/'sparse_report.json',{'oof_f1':float(f1_score(y,oof.argmax(1),average='macro'))})
    return oof,probabilities


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('compact_run'))
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    args = parser.parse_args()
    compute(args.run,args.data_dir)
