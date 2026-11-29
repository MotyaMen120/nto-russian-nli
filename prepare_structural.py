"""Precompute the independent CPU component while neural training is running."""
import argparse
import json
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
import run_solution as run
import solution as sol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('compact_run'))
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    args = parser.parse_args()
    manifest = json.loads((args.run/'manifest.json').read_text(encoding='utf-8'))
    train,test,tp,ep = run.read_data(args.data_dir)
    assert run.sha_file(tp)==manifest['train_sha'] and run.sha_file(ep)==manifest['test_sha']
    for path,expected in manifest['sources'].items():
        assert run.sha_file(Path(path))==expected
    folds = run.group_folds(train,manifest['seed'])
    y = train.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    a,b,gt,*_ = sol.extract_all_features(train)
    c,d,ge,*_ = sol.extract_all_features(test)
    x = np.hstack([a,b,sol.extract_addon_v6(train,gt)])
    z = np.hstack([c,d,sol.extract_addon_v6(test,ge)])
    assert np.isfinite(x).all() and np.isfinite(z).all()
    oof = np.empty((len(train),3))
    for f in range(5):
        idx = np.where(folds==f)[0]
        path = args.run/f'structural_{f}.npz'
        if path.exists():
            with np.load(path) as ck:
                oof[idx] = ck['val_probs']
            continue
        model = CatBoostClassifier(iterations=650,depth=4,learning_rate=.04,l2_leaf_reg=10,
            loss_function='MultiClass',random_seed=manifest['seed']+f,thread_count=4,
            verbose=False,allow_writing_files=False)
        model.fit(x[folds!=f],y[folds!=f])
        vp,tp = model.predict_proba(x[idx]),model.predict_proba(z)
        oof[idx] = vp
        run.atomic_npz(path,val_probs=vp,test_probs=tp,
                       val_ids=train.id.to_numpy(dtype=str)[idx],test_ids=test.id.to_numpy(dtype=str))
        print(f'structural fold {f}: F1={f1_score(y[idx],vp.argmax(1),average="macro"):.6f}',flush=True)
    result = {'input_only_oof_f1':float(f1_score(y,oof.argmax(1),average='macro'))}
    run.atomic_json(args.run/'structural_baseline.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
