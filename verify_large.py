"""Independently recompute OOF metrics and final CSV from saved fold predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
import pandas as pd
import run_large as run
import solution as sol


def probabilities(array, rows):
    assert array.shape == (rows,3)
    assert np.isfinite(array).all() and (array>=0).all() and (array<=1).all()
    np.testing.assert_allclose(array.sum(1),1,atol=1e-4)


def verify_pairs(root,train,test,y,gt,ge,manifest):
    signature = json.loads((root/'pair_rank_manifest.json').read_text(encoding='utf-8'))
    assert signature['source_sha']==run.sha_file(Path('train_pair_rank_large.py'))
    assert signature['base']==manifest
    with np.load(root/'pair_rank_predictions.npz',allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck['train_ids'],train.id)
        np.testing.assert_array_equal(ck['test_ids'],test.id)
        pairs,test_pairs = ck['pairs'],ck['test_pairs']
        oof,pred,folds = ck['oof'],ck['test'],ck['pair_folds']
    np.testing.assert_array_equal(pairs,np.array([p[:2] for p in sol.get_candidate_sc_pairs(gt)]))
    np.testing.assert_array_equal(test_pairs,np.array([p[:2] for p in sol.get_candidate_sc_pairs(ge)]))
    for array in [oof,pred]:
        assert np.isfinite(array).all() and (array>=0).all() and (array<=1).all()
    unique = train.text.unique().copy(); np.random.RandomState(742).shuffle(unique)
    mapping = {text:i%3 for i,text in enumerate(unique)}
    np.testing.assert_array_equal(folds,[mapping[train.text.iloc[u]] for u,v in pairs])
    test_by_fold = []
    for f in range(3):
        idx = np.where(folds==f)[0]
        with np.load(root/f'pair_rank_fold_{f}.npz',allow_pickle=False) as ck:
            np.testing.assert_array_equal(ck['val_pair_ids'],train.id.to_numpy()[pairs[idx]])
            np.testing.assert_array_equal(ck['test_pair_ids'],test.id.to_numpy()[test_pairs])
            np.testing.assert_allclose(ck['val_probs'],oof[idx],atol=1e-7)
            test_by_fold.append(ck['test_probs'])
    np.testing.assert_allclose(pred,np.mean(test_by_fold,axis=0),atol=1e-7)
    def dictionary(indices,values):
        output = {}
        for (u,v),value in zip(indices,values):
            output[u,v] = float(value); output[v,u] = float(1-value)
        return output
    eligible = np.array([{y[u],y[v]}=={0,2} for u,v in pairs])
    accuracy = float(((oof[eligible]>.5)==(y[pairs[eligible,0]]==2)).mean())
    expected = json.loads((root/'pair_rank_report.json').read_text(encoding='utf-8'))['sc_accuracy']
    np.testing.assert_allclose(accuracy,expected,atol=1e-12)
    return dictionary(pairs,oof),dictionary(test_pairs,pred),accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('large_run'))
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    args = parser.parse_args()
    root = args.run
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    report = json.loads((root/'report.json').read_text(encoding='utf-8'))
    assert report['complete']
    train,test,tp,ep = run.read_data(args.data_dir)
    assert manifest['train_sha']==run.sha_file(tp) and manifest['test_sha']==run.sha_file(ep)
    for path,expected in manifest['sources'].items():
        assert run.sha_file(Path(path))==expected,path
    y = train.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    folds = run.group_folds(train,manifest['seed'])
    oof = np.empty((len(train),3),dtype=np.float32); test_probs = []
    structural = np.empty_like(oof); structural_test = []
    train_seconds = 0.
    for f in range(3):
        idx = np.where(folds==f)[0]
        with np.load(root/f'fold_{f}.npz',allow_pickle=False) as ck:
            np.testing.assert_array_equal(ck['val_ids'],train.id.to_numpy()[idx])
            np.testing.assert_array_equal(ck['test_ids'],test.id.to_numpy())
            probabilities(ck['val_probs'],len(idx)); probabilities(ck['test_probs'],len(test))
            oof[idx] = ck['val_probs']; test_probs.append(ck['test_probs'])
        with np.load(root/f'structural_{f}.npz',allow_pickle=False) as ck:
            probabilities(ck['val_probs'],len(idx)); probabilities(ck['test_probs'],len(test))
            structural[idx] = ck['val_probs']; structural_test.append(ck['test_probs'])
        train_seconds += json.loads((root/f'fold_{f}_metrics.json').read_text(encoding='utf-8'))['seconds']
    neural_test = np.mean(test_probs,axis=0)
    structural_test = np.mean(structural_test,axis=0)
    with np.load(root/'predictions.npz',allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck['train_ids'],train.id)
        np.testing.assert_array_equal(ck['test_ids'],test.id)
        np.testing.assert_allclose(ck['neural_oof'],oof,atol=1e-7)
        np.testing.assert_allclose(ck['neural_test'],neural_test,atol=1e-7)
        np.testing.assert_allclose(ck['structural_oof'],structural,atol=1e-7)
        np.testing.assert_allclose(ck['structural_test'],structural_test,atol=1e-7)
    xt,_,gt,*_ = sol.extract_all_features(train)
    xe,_,ge,*_ = sol.extract_all_features(test)
    w,k = report['selected']['structural_weight'],report['selected']['penalty']
    prediction = run.decode((1-w)*oof+w*structural,gt,xt,k)
    test_prediction = run.decode((1-w)*neural_test+w*structural_test,ge,xe,k)
    score = float(f1_score(y,prediction,average='macro'))
    np.testing.assert_allclose(score,report['selected']['oof_f1'],atol=1e-12)
    submission = pd.read_csv(root/'submission.csv')
    run.validate_submission(submission,test)
    np.testing.assert_array_equal(submission.label,np.array(run.LABELS)[test_prediction])
    result = {'verified':True,'rows':len(submission),'oof_f1':score,
              'total_fold_training_seconds':train_seconds,
              'class_counts':submission.label.value_counts().to_dict()}
    if (root/'final_report.json').exists():
        final = json.loads((root/'final_report.json').read_text(encoding='utf-8'))
        assert final['source_sha256']==run.sha_file(Path('finalize_large.py'))
        config = final['selected']
        if config['kind']=='blend':
            sparse_manifest = json.loads((root/'sparse_manifest.json').read_text(encoding='utf-8'))
            assert sparse_manifest['source_sha']==run.sha_file(Path('train_sparse_large.py'))
            with np.load(root/'sparse_predictions.npz',allow_pickle=False) as ck:
                np.testing.assert_array_equal(ck['train_ids'],train.id)
                np.testing.assert_array_equal(ck['test_ids'],test.id)
                lexical,lexical_test = ck['oof'],ck['test']
        weight,penalty = config['cpu_weight'],config['penalty']
        if config['kind']=='base':
            vp = (1-weight)*oof+weight*structural
            tp = (1-weight)*neural_test+weight*structural_test
        else:
            def softened(prob):
                prob = np.maximum(prob.astype(np.float64),1e-9)**(1/config['temperature'])
                return prob/prob.sum(1,keepdims=True)
            vp = (1-weight)*softened(oof)+weight*(.5*structural+.5*lexical)
            tp = (1-weight)*softened(neural_test)+weight*(.5*structural_test+.5*lexical_test)
        if (root/'pair_rank_predictions.npz').exists():
            pair_oof,pair_test,pair_accuracy = verify_pairs(root,train,test,y,gt,ge,manifest)
            result['pair_sc_accuracy'] = pair_accuracy
        else:
            assert config['pair_weight']==0
            pair_oof,pair_test = {},{}
        from finalize_large import decode_pair
        final_pred = decode_pair(vp,gt,xt,penalty,pair_oof,
                                 config['pair_weight'],config['post_cap'])
        final_test_pred = decode_pair(tp,ge,xe,penalty,pair_test,
                                      config['pair_weight'],config['post_cap'])
        final_csv = pd.read_csv(root/'submission_final.csv')
        run.validate_submission(final_csv,test)
        np.testing.assert_array_equal(final_csv.label,np.array(run.LABELS)[final_test_pred])
        final_score = float(f1_score(y,final_pred,average='macro'))
        np.testing.assert_allclose(final_score,final['oof_f1'],atol=1e-12)
        result['final_oof_f1'] = final_score
        result['final_class_counts'] = final_csv.label.value_counts().to_dict()
    run.atomic_json(root/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
