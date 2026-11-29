"""Offline binary refinement of S/C minimal pairs using existing OOF caches.

Run audit_improve.py first, then: py -3.12 pair_refine.py
Inherits the diagnostic-only validation limitations documented in audit_results/report.json.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
import solution as sol
import train_transformer_nli_v2 as legacy
from audit_improve import score, fingerprint


def main():
    root = Path('audit_results')
    train_path, test_path = sol.find_data_files()
    tr, te = pd.read_csv(train_path), pd.read_csv(test_path)
    report = json.loads((root/'report.json').read_text(encoding='utf-8'))
    assert report['train_fingerprint'] == fingerprint(tr)
    assert report['test_fingerprint'] == fingerprint(te)
    y = tr.label.map(sol.LABEL2ID).to_numpy()
    z = np.load(root/'experiment_predictions.npz')
    folds = z['folds']
    _, _, gt, *_ = sol.extract_all_features(tr)
    _, _, ge, *_ = sol.extract_all_features(te)
    xt = np.load(root/'features_train.npz')['X']
    xe = np.load(root/'features_test.npz')['X']
    # Only the complete caches named in the audit are accepted.
    ot, et = [], []
    for c in report['caches']:
        if 'excluded' in c:
            continue
        name, col = c['name'].split(':')
        with np.load(name+'.npz') as ck:
            col = int(col)*3
            ot.append(ck['oof_trans'][:,col:col+3])
            et.append(ck['test_trans'][:,col:col+3])
    xt = np.hstack([xt, np.log(np.clip(np.hstack(ot), 1e-6, 1))])
    xe = np.hstack([xe, np.log(np.clip(np.hstack(et), 1e-6, 1))])
    pt, pe = sol.get_candidate_sc_pairs(gt), sol.get_candidate_sc_pairs(ge)

    def features(x, pairs):
        a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
        shared = np.array([[p[2], p[3]] for p in pairs])
        forward = np.hstack([x[a], x[b], x[a]-x[b], shared])
        reverse = np.hstack([x[b], x[a], x[b]-x[a], shared])
        return np.nan_to_num(forward), np.nan_to_num(reverse)

    a, ar = features(xt, pt); b, br = features(xe, pe)
    valid = np.array([{y[u], y[v]} == {0, 2} for u,v,*_ in pt])
    pair_y = np.array([int(y[u] == 2) for u,v,*_ in pt])
    pair_folds = np.array([folds[u] for u,v,*_ in pt])
    op = np.zeros(len(pt)); ep = np.zeros(len(pe))
    for f in range(5):
        train = valid & (pair_folds != f); val = pair_folds == f
        model = CatBoostClassifier(iterations=600, depth=4, learning_rate=.03,
            l2_leaf_reg=12, loss_function='Logloss', random_seed=1042+f,
            thread_count=6, verbose=False, allow_writing_files=False)
        model.fit(np.vstack([a[train], ar[train]]),
                  np.concatenate([pair_y[train], 1-pair_y[train]]))
        op[val] = .5*(model.predict_proba(a[val])[:,1] + 1-model.predict_proba(ar[val])[:,1])
        ep += .5*(model.predict_proba(b)[:,1] + 1-model.predict_proba(br)[:,1])/5
        m = valid & val
        print(f'pair fold={f} S/C accuracy={np.mean((op[m]>.5)==pair_y[m]):.5f}', flush=True)
    dp, de = {}, {}
    for (u,v,*_), p in zip(pt, op):
        dp[u,v] = float(p); dp[v,u] = float(1-p)
    for (u,v,*_), p in zip(pe, ep):
        de[u,v] = float(p); de[v,u] = float(1-p)
    rows = []
    for name in ['cat', 'blend']:
        for w in [0., .5, 1., 2.]:
            kw = dict(fam2_minpair_dup_pen=2.5, fam2_other_sc_dup_pen=2.5,
                      fam2_other_nn_dup_pen=0., fam2_nonmin_sc_pen=0.,
                      fam3_dup_pen=2.5, hub_n_pen=0., third_s_pen=0.,
                      post_cap2_pen=0., pair_weight=w, post5_min1_pen=0.)
            pred = legacy.decode_post_groups_gm(z[name+'_oof'], dp, gt, xt, **kw)
            test = legacy.decode_post_groups_gm(z[name+'_test'], de, ge, xe, **kw)
            rows.append((score(y,pred),name,w,pred,test))
            print(name,w,rows[-1][0],flush=True)
    selector = np.zeros(len(y),dtype=int)
    for f in range(5):
        chosen = max(rows,key=lambda r: score(y[folds!=f],r[3][folds!=f]))
        selector[folds==f] = chosen[3][folds==f]
    best = max(rows,key=lambda r:r[0])
    result = {'recipes':[{'f1':s,'base':n,'weight':w} for s,n,w,_,_ in rows],
              'selected':{'diagnostic_f1':best[0],'base':best[1],'weight':best[2]},
              'crossfit_recipe_selection_f1':score(y,selector),
              'sc_pair_accuracy':float(((op[valid]>.5)==pair_y[valid]).mean()),
              'limitations':report['limitations']}
    out = pd.DataFrame({'id':te.id,'label':np.array(sol.LABELS)[best[4]]})
    assert out.id.is_unique and set(out.id)==set(te.id) and out.label.isin(sol.LABELS).all()
    out.to_csv(root/'submission_pair_candidate.csv',index=False)
    errors = tr.assign(prediction=np.array(sol.LABELS)[best[3]],fold=folds)
    errors.loc[y!=best[3]].to_csv(root/'pair_errors.csv',index=False)
    np.savez_compressed(root/'pair_predictions.npz',pair_oof=op,pair_test=ep,
                        selected_oof=best[3],selected_test=best[4])
    original = pd.read_csv('submission_grandmaster_final.csv').set_index('id').loc[te.id,'label']
    result['changed_from_grandmaster'] = int((out.label.to_numpy()!=original.to_numpy()).sum())
    (root/'pair_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result['selected']),flush=True)


if __name__ == '__main__':
    main()
