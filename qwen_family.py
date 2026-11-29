"""Combine a local Qwen adapter with a supervised prior on labels within each post."""
import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import f1_score

import run_solution as run
import solution as sol


def features(frame):
    raw = frame[['text', 'claim']]
    numeric, extra, groups, *_ = sol.extract_all_features(raw)
    return np.column_stack((numeric, extra, sol.extract_addon_v6(raw, groups))), groups


@lru_cache(maxsize=6)
def assignments(size):
    return np.array(list(product(range(3), repeat=size)), dtype=np.int16)


def families(group, numeric):
    rows, clusters, similarity = group
    for cluster in clusters:
        if len(cluster) == 1:
            yield 'single', list(cluster)
        elif len(cluster) == 2:
            yield ('minimal' if numeric[rows[cluster[0]], 57] else 'other_pair'), list(cluster)
        else:
            _, first, second = max((similarity[i, j], i, j) for i, j in combinations(cluster, 2))
            third = next(i for i in cluster if i not in (first, second))
            if similarity[second, third] > similarity[first, third]:
                first, second = second, first
            yield 'triple', [first, second, third]


def learn_family_prior(groups, numeric, labels):
    counts = {kind: np.full(3 ** size, .5) for kind, size in
              [('single', 1), ('minimal', 2), ('other_pair', 2), ('triple', 3)]}
    for group in groups:
        rows = np.asarray(group[0])
        for kind, nodes in families(group, numeric):
            values = labels[rows[nodes]]
            shape = (3,) * len(nodes)
            if len(nodes) == 2:
                # The row order in a pair carries no information.
                for order in [values, values[::-1]]:
                    counts[kind][np.ravel_multi_index(tuple(order), shape)] += .5
            else:
                counts[kind][np.ravel_multi_index(tuple(values), shape)] += 1.
    return {kind: np.log(c / c.sum()) for kind, c in counts.items()}


def prepare_posts(groups, numeric, qwen, structural, priors):
    output = []
    for group in groups:
        rows = np.asarray(group[0])
        choices = assignments(len(rows))
        positions = np.arange(len(rows))
        columns = [np.log(np.clip(p[rows], 1e-10, 1))[positions, choices].sum(axis=1)
                   for p in (qwen, structural)]
        joint = np.zeros(len(choices))
        for kind, nodes in families(group, numeric):
            pattern = np.ravel_multi_index(choices[:, nodes].T, (3,) * len(nodes))
            joint += priors[kind][pattern]
        columns.append(joint)
        # Keep exceptional assignments possible. In train no label occurs >2 times per post.
        overflow = sum(np.maximum((choices == c).sum(axis=1) - 2, 0) for c in range(3))
        output.append((rows, np.column_stack(columns), -8. * overflow))
    return output


def fit_weights(posts, labels):
    center = np.array([.5, .7, .7])
    truth = [np.ravel_multi_index(tuple(labels[rows]), (3,) * len(rows)) for rows, _, _ in posts]

    def objective(weights):
        loss, gradient = 0., np.zeros(3)
        for (_, scores, offset), target in zip(posts, truth):
            logits = scores @ weights + offset
            loss += logsumexp(logits) - logits[target]
            gradient += softmax(logits) @ scores - scores[target]
        delta = weights - center
        return loss / len(posts) + .025 * delta @ delta, gradient / len(posts) + .05 * delta

    result = minimize(objective, center, jac=True, bounds=[(.05, 4.)] * 3, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def predict_posts(posts, weights, size):
    pred = np.full(size, -1, dtype=int)
    for rows, scores, offset in posts:
        pred[rows] = assignments(len(rows))[np.argmax(scores @ weights + offset)]
    if np.any(pred < 0):
        raise ValueError('Missing predictions for some posts')
    return pred


def load_probabilities(path, ids):
    with np.load(path, allow_pickle=False) as data:
        saved = pd.Index(data['ids'])
        if not saved.is_unique or set(saved) != set(ids):
            raise ValueError(f'Wrong IDs in {path}')
        prob = data['probabilities'][saved.get_indexer(ids)]
    if prob.shape != (len(ids), 3) or not np.isfinite(prob).all() or (prob < 0).any():
        raise ValueError(f'Invalid probabilities in {path}')
    np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-5)
    return prob


def is_calibration(text):
    # Immutable, independent of labels. Roughly 40% calibration and 60% evaluation.
    digest = hashlib.sha256(('family-cal-v1:' + text).encode()).digest()
    return int.from_bytes(digest[:8], 'big') % 5 < 2


def metrics(labels, predictions, mask):
    y, pred = labels[mask], predictions[mask]
    f1 = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {'macro_f1': float(f1.mean()), 'errors': int((y != pred).sum()),
            'class_f1': dict(zip(run.LABELS, f1.tolist()))}


def paired_interval(rows_by_post, true, pred, reference):
    # Each bootstrap draw samples entire posts. Compute F1 from pooled confusion matrices.
    rng = np.random.default_rng(932)
    def per_post(values):
        return np.array([np.bincount(3*true[rows] + values[rows], minlength=9)
                         for rows in rows_by_post])
    def scores(conf):
        conf = conf.reshape(-1, 3, 3)
        return (2*np.diagonal(conf, axis1=1, axis2=2) /
                np.maximum(1, conf.sum(axis=1) + conf.sum(axis=2))).mean(axis=1)
    draws = rng.multinomial(len(rows_by_post), np.full(len(rows_by_post), 1/len(rows_by_post)), size=4000)
    diff = scores(draws @ per_post(pred)) - scores(draws @ per_post(reference))
    return np.quantile(diff, [.025, .975]).tolist()


def solve(data_dir, qwen_dir, output, reference_errors=None, epoch=2):
    train, test, train_file, test_file = run.read_data(data_dir)
    meta = json.loads((qwen_dir/'metrics.json').read_text(encoding='utf-8'))
    if meta['train_sha'] != run.sha_file(train_file) or meta['epochs'][-1]['epoch'] != epoch:
        raise ValueError(f'Expected the Qwen run through epoch {epoch} on this train file')
    if 'test_sha' in meta and meta['test_sha'] != run.sha_file(test_file):
        raise ValueError('The saved Qwen probabilities were computed for different test inputs')
    folds = run.group_folds(train, 2027)
    fit = train.loc[folds != 0].reset_index(drop=True)
    val = train.loc[folds == 0].reset_index(drop=True)
    if set(fit.text) & set(val.text):
        raise ValueError('Training and validation posts overlap')
    qv = load_probabilities(qwen_dir/f'validation_epoch_{epoch}.npz', val.id)
    qt = load_probabilities(qwen_dir/'test_predictions.npz', test.id)
    x, fit_groups = features(fit)
    vx, val_groups = features(val)
    tx, test_groups = features(test)
    print('Input-only features extracted', flush=True)
    y = fit.label.map(sol.LABEL2ID).to_numpy()
    yv = val.label.map(sol.LABEL2ID).to_numpy()
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
                              random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
    tree.fit(x, y)
    np.testing.assert_array_equal(tree.classes_, [0, 1, 2])
    cv, ct = tree.predict_proba(vx), tree.predict_proba(tx)
    prior = learn_family_prior(fit_groups, x, y)
    vp = prepare_posts(val_groups, vx, qv, cv, prior)
    tp = prepare_posts(test_groups, tx, qt, ct, prior)
    calibration = val.text.map(is_calibration).to_numpy()
    weights = fit_weights([post for post in vp if calibration[post[0][0]]], yv)
    pred = predict_posts(vp, weights, len(val))
    test_pred = predict_posts(tp, weights, len(test))
    output.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({'id': test.id, 'label': np.asarray(run.LABELS)[test_pred]})
    run.validate_submission(submission, test)
    tmp = output/'submission.tmp'
    submission.to_csv(tmp, index=False)
    tmp.replace(output/'submission_qwen_family.csv')
    scores = {'raw_qwen': qv.argmax(axis=1), 'family_model': pred}
    # Optional historical reference solely for paired reporting; never used for predictions.
    if reference_errors is not None:
        errors = pd.read_csv(reference_errors).set_index('id')
        scores['compact_reference'] = np.array([sol.LABEL2ID[errors.at[i, 'prediction']]
            if i in errors.index else int(label) for i, label in zip(val.id, yv)])
    report = {'qwen_train_rows': len(fit), 'weights_qwen_structural_family': weights.tolist(),
              'holdout_rows': len(val), 'holdout_posts': int(val.text.nunique())}
    for name, mask in [('calibration', calibration), ('evaluation', ~calibration)]:
        report[name] = {'rows': int(mask.sum()), 'posts': int(val.loc[mask, 'text'].nunique()),
                        **{key: metrics(yv, values, mask) for key, values in scores.items()}}
    rows_eval = [rows for rows, _, _ in vp if not calibration[rows[0]]]
    for key, reference in scores.items():
        if key == 'family_model':
            continue
        report['evaluation'][key+'_comparison'] = {
            'corrected': int(((reference != yv) & (pred == yv) & ~calibration).sum()),
            'introduced': int(((reference == yv) & (pred != yv) & ~calibration).sum()),
            'delta_macro_f1_paired_bootstrap_95pct': paired_interval(rows_eval, yv, pred, reference)}
    run.atomic_npz(output/'validation.npz', ids=val.id.to_numpy(dtype=str), true=yv,
                   calibration=calibration, **scores)
    report['rows_written'] = len(submission)
    report['csv_sha256'] = run.sha_file(output/'submission_qwen_family.csv')
    run.atomic_json(output/'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--qwen-dir', type=Path, default=Path('qwen_qlora_7b'))
    parser.add_argument('--output', type=Path, default=Path('gemini_review'))
    parser.add_argument('--reference-errors', type=Path, help='Optional historical comparison for the report')
    parser.add_argument('--epoch', type=int, choices=[1,2], default=2)
    args = parser.parse_args()
    solve(args.data_dir, args.qwen_dir, args.output, args.reference_errors, args.epoch)
