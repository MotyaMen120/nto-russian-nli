"""Compare frozen probability sources with post-grouped calibration folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import softmax

import qwen_family as family
import run_solution as run
import solution as sol
from targeted_post_tta import select_posts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('probabilities', nargs='+', type=Path)
    args = parser.parse_args()
    train, _, tr, _ = run.read_data(args.data_dir)
    folds = run.group_folds(train, 2027)
    fit = train.loc[folds != 0].reset_index(drop=True)
    val = train.loc[folds == 0].reset_index(drop=True)
    y = fit.label.map(sol.LABEL2ID).to_numpy()
    truth = val.label.map(sol.LABEL2ID).to_numpy()
    x, xgroups = family.features(fit)
    vx, vgroups = family.features(val)
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
        random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
    tree.fit(x, y)
    structural = tree.predict_proba(vx)
    prior = family.learn_family_prior(xgroups, x, y)
    calibration = val.text.map(family.is_calibration).to_numpy()
    partitions = np.array([hashlib.sha256(('audit:'+post).encode()).digest()[0] % 4 for post in val.text])
    reports = {}
    for root in args.probabilities:
        meta = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
        if meta['train_sha'] != run.sha_file(tr):
            raise ValueError(f'Wrong dataset in {root}')
        epoch = meta['epochs'][-1]['epoch']
        probs = family.load_probabilities(root/f'validation_epoch_{epoch}.npz', val.id)
        prepared = family.prepare_posts(vgroups, vx, probs, structural, prior)
        calibration_posts = [p for p in prepared if calibration[p[0][0]]]
        predictions = np.full(len(val), -1)
        for k in range(4):
            training = [p for p in calibration_posts if partitions[p[0][0]] != k]
            weights = family.fit_weights(training, truth)
            current = family.predict_posts(prepared, weights, len(val))
            held = calibration & (partitions==k)
            predictions[held] = current[held]
        weights = family.fit_weights(calibration_posts, truth)
        final = family.predict_posts(prepared, weights, len(val))
        if 'base_weights' not in reports:
            reports['base_weights'] = weights.tolist()
        frozen = family.predict_posts(prepared, np.array(reports['base_weights']), len(val))
        if root == args.probabilities[0]:
            split_posts = [p for p in prepared if len(p[0]) > 1]
            def posterior_error(post):
                rows, scores, offset = post
                posterior = softmax(scores @ weights + offset)
                assignments = family.assignments(len(rows))
                return float((posterior @ (assignments != final[rows])).max())
            budget = len(select_posts(val, probs))
            gated = {
                'row_margin': [g.index.to_numpy() for g in select_posts(val, probs)],
                'decoder_posterior': [p[0] for p in sorted(
                    split_posts, key=lambda p: (-posterior_error(p), val.id.iloc[p[0]].min())
                )[:budget]]
            }
            reports['error_coverage'] = {}
            for name, groups in gated.items():
                indices = np.concatenate(groups)
                errors = indices[final[indices] != truth[indices]]
                reports['error_coverage'][name] = {
                    'posts': len(groups),
                    'calibration': int(calibration[errors].sum()),
                    'evaluation': int((~calibration[errors]).sum())
                }
        reports[str(root)] = {'calibration_cross_fitted': family.metrics(truth, predictions, calibration),
            'evaluation_refitted': family.metrics(truth, final, ~calibration),
            'evaluation_base_weights': family.metrics(truth, frozen, ~calibration)}
    run.atomic_json(args.output, reports)
    print(json.dumps(reports, indent=2))


if __name__=='__main__':
    main()
