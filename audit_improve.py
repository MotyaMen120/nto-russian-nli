"""Offline audit and inexpensive stacking experiment over existing NLI caches.

Run: py -3.12 audit_improve.py
The legacy OOF caches have no data/config fingerprints. Scores here are diagnostic:
cross-fitting a stacker does not remove indirect leakage from its base OOF models.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, confusion_matrix
import solution as sol
import train_transformer_nli_v2 as legacy

OUT = Path('audit_results')
LABELS = sol.LABELS


def score(y, p):
    return float(f1_score(y, p, labels=[0, 1, 2], average='macro'))


def fingerprint(df):
    return hashlib.sha256(df.to_csv(index=False).encode('utf-8')).hexdigest()


def structural(df, name):
    path = OUT / f'features_{name}.npz'
    sig = fingerprint(df.drop(columns=['label'], errors='ignore'))
    start = time.time()
    base, extra, groups, *_ = sol.extract_all_features(df)
    addon = sol.extract_addon_v6(df, groups)
    x = np.hstack([base, extra, addon])
    np.savez_compressed(path, X=x, base=base, addon=addon, fingerprint=sig)
    print(f'{name}: features {x.shape}, {time.time()-start:.1f}s', flush=True)
    return x, groups, base, addon


def load_blocks(train, test):
    blocks, tests, names, records = [], [], [], []
    y = train.label.map(sol.LABEL2ID).to_numpy()
    for path in sorted(Path('.').glob('ckpt_*.npz')):
        with np.load(path) as z:
            if not {'oof_trans', 'test_trans', 'done_mask'} <= set(z.files):
                continue
            o, t, done = z['oof_trans'], z['test_trans'], z['done_mask']
            for j in range(o.shape[1] // 3):
                mask = done[j] if done.ndim == 2 else done
                name = f'{path.stem}:{j}'
                rec = {'name': name, 'done': mask.tolist()}
                if not mask.all():
                    rec['excluded'] = 'Incomplete folds'
                    records.append(rec)
                    continue
                a, b = o[:, 3*j:3*j+3], t[:, 3*j:3*j+3]
                assert a.shape == (len(train), 3) and b.shape == (len(test), 3)
                assert np.isfinite(a).all() and np.isfinite(b).all()
                assert np.allclose(a.sum(1), 1, atol=1e-4)
                assert np.allclose(b.sum(1), 1, atol=1e-4)
                rec['macro_f1'] = score(y, a.argmax(1))
                rec['errors'] = int((y != a.argmax(1)).sum())
                blocks.append(a); tests.append(b); names.append(name)
                records.append(rec)
                print(name, rec['macro_f1'], flush=True)
    return blocks, tests, names, records


def main():
    OUT.mkdir(exist_ok=True)
    train_path, test_path = sol.find_data_files()
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    assert not set(train.text) & set(test.text)
    y = train.label.map(sol.LABEL2ID).to_numpy()
    u = train.text.unique().copy()
    np.random.RandomState(sol.SEED).shuffle(u)
    mapping = {t: i % 5 for i, t in enumerate(u)}
    folds = train.text.map(mapping).to_numpy()
    blocks, tests, names, records = load_blocks(train, test)
    report = {'train_fingerprint': fingerprint(train), 'test_fingerprint': fingerprint(test),
              'caches': records, 'limitations': [
                  'Legacy caches contain no row IDs or training configuration fingerprints.',
                  'Meta-level CV has indirect leakage through legacy base OOF training.',
                  'Pseudo-label teacher also saw validation labels in other folds.',
                  'Scores are local diagnostics, not leaderboard scores or independent generalization estimates.'
              ]}
    xt, gt, bt, at = structural(train, 'train')
    xe, ge, be, ae = structural(test, 'test')
    # Small fixed blend: stronger models receive equal weight; weaker models excluded.
    strong = [i for i, a in enumerate(blocks) if score(y, a.argmax(1)) >= .89]
    blend = np.mean([blocks[i] for i in strong], axis=0)
    blend_test = np.mean([tests[i] for i in strong], axis=0)
    report['blend_models'] = [names[i] for i in strong]
    report['raw_blend_f1'] = score(y, blend.argmax(1))
    shared_errors = np.all(np.stack([a.argmax(1) != y for a in blocks]), axis=0)
    report['all_base_models_wrong_rows'] = int(shared_errors.sum())
    train.loc[shared_errors].to_csv(OUT/'shared_base_errors.csv', index=False)
    # Family features are deterministic functions of inputs and predictions, no labels.
    om, tm = np.hstack(blocks), np.hstack(tests)
    weights = [1 / len(strong) if i in strong else 0 for i in range(len(blocks))]
    ft, _ = legacy.build_trans_family_features(om, gt, weights)
    fe, _ = legacy.build_trans_family_features(tm, ge, weights)
    x = np.nan_to_num(np.hstack([xt, ft]), nan=0, posinf=20, neginf=-20)
    z = np.nan_to_num(np.hstack([xe, fe]), nan=0, posinf=20, neginf=-20)
    configs = [(4, 700, 8), (5, 850, 12)]
    oofs, preds = [], []
    for depth, iterations, reg in configs:
        p = np.zeros((len(train), 3)); q = np.zeros((len(test), 3))
        for f in range(5):
            model = CatBoostClassifier(iterations=iterations, depth=depth,
                learning_rate=.035, l2_leaf_reg=reg, loss_function='MultiClass',
                random_seed=42+f, thread_count=6, verbose=False, allow_writing_files=False)
            # Fixed training length: held-out labels are never passed to fit.
            model.fit(x[folds != f], y[folds != f])
            p[folds == f] = model.predict_proba(x[folds == f])
            q += model.predict_proba(z) / 5
            print(f'cat depth={depth} fold={f} F1={score(y[folds==f],p[folds==f].argmax(1)):.5f}', flush=True)
        oofs.append(p); preds.append(q)
        report[f'cat_depth_{depth}_f1'] = score(y, p.argmax(1))
    cat = np.mean(oofs, axis=0); cat_test = np.mean(preds, axis=0)
    # Compare a few fixed recipes; do not search thousands of decoder configurations.
    recipes = [('blend', blend, blend_test), ('cat', cat, cat_test),
               ('half', .5*cat+.5*blend, .5*cat_test+.5*blend_test)]
    results = []
    for name, p, q in recipes:
        for penalty in [0., 2.5, 5.]:
            kw = dict(fam2_minpair_dup_pen=penalty, fam2_other_sc_dup_pen=penalty,
                      fam2_other_nn_dup_pen=0., fam2_nonmin_sc_pen=0.,
                      fam3_dup_pen=penalty, hub_n_pen=0., third_s_pen=0.,
                      post_cap2_pen=0., pair_weight=0., post5_min1_pen=0.)
            a = legacy.decode_post_groups_gm(p, {}, gt, xt, **kw) if penalty else p.argmax(1)
            b = legacy.decode_post_groups_gm(q, {}, ge, xe, **kw) if penalty else q.argmax(1)
            results.append((score(y, a), name, penalty, a, b))
            print(f'{name} penalty={penalty}: {results[-1][0]:.6f}', flush=True)
    best = max(results, key=lambda r:r[0])
    report['recipes'] = [{'name':n,'penalty':k,'f1':s} for s,n,k,_,_ in results]
    selector_oof = np.empty(len(train), dtype=int)
    selector_configs = []
    for f in range(5):
        chosen = max(results, key=lambda r: score(y[folds != f], r[3][folds != f]))
        selector_oof[folds == f] = chosen[3][folds == f]
        selector_configs.append({'fold':f, 'name':chosen[1], 'penalty':chosen[2]})
    report['crossfit_recipe_selection_f1'] = score(y, selector_oof)
    report['crossfit_recipe_configs'] = selector_configs
    report['selected'] = {'name':best[1], 'penalty':best[2], 'diagnostic_f1':best[0]}
    report['confusion_matrix'] = confusion_matrix(y, best[3]).tolist()
    report['fold_f1'] = [score(y[folds==f], best[3][folds==f]) for f in range(5)]
    out = pd.DataFrame({'id':test.id, 'label':np.array(LABELS)[best[4]]})
    assert out.id.is_unique and len(out) == len(test) and out.label.isin(LABELS).all()
    out.to_csv(OUT/'submission_candidate.csv', index=False)
    comparisons = {}
    for path in Path('.').glob('submission*.csv'):
        old = pd.read_csv(path)
        valid = (list(old.columns)==['id','label'] and old.id.is_unique and
                 set(old.id)==set(test.id) and old.label.isin(LABELS).all())
        comparisons[path.name] = {'valid':bool(valid)}
        if valid:
            old_labels = old.set_index('id').loc[test.id, 'label'].to_numpy()
            comparisons[path.name]['changed_rows'] = int((old_labels != out.label.to_numpy()).sum())
    report['submissions'] = comparisons
    errors = train.copy()
    errors['prediction'] = np.array(LABELS)[best[3]]
    errors['fold'] = folds
    errors['model_disagreement'] = np.std(np.stack(blocks), axis=0).mean(1)
    errors.loc[y != best[3]].sort_values('model_disagreement', ascending=False).to_csv(OUT/'errors.csv', index=False)
    np.savez_compressed(OUT/'experiment_predictions.npz', cat_oof=cat, cat_test=cat_test,
        blend_oof=blend, blend_test=blend_test, folds=folds, selected_oof=best[3], selected_test=best[4])
    (OUT/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['selected'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
