"""Check a fixed checkpoint blend on the archived, post-grouped calibration split."""

import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import softmax

import llm_mix99 as mix
import qwen_family as family
import run_solution as run
import solution as sol
from targeted_post_tta import select_posts


def load_epoch_one(checkpoint, row_dir, train_digest, ids):
    old = json.loads((checkpoint/'metrics.json').read_text(encoding='utf-8'))
    reference = json.loads((row_dir/'metrics.json').read_text(encoding='utf-8'))
    if old['train_sha'] != train_digest or any(old[k] != reference[k] for k in ('source_sha', 'model', 'epochs')):
        raise ValueError('Expected checkpoint 1 from the frozen second-epoch Qwen run')
    return family.load_probabilities(checkpoint/'validation_epoch_1.npz', ids)


def combine(early, late, indices):
    result = late.copy()
    a = np.log(np.clip(early[indices].astype(np.float64), 1e-12, 1))
    b = np.log(np.clip(late[indices].astype(np.float64), 1e-12, 1))
    result[indices] = softmax(.2 * a + .8 * b, axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--checkpoint', type=Path, default=Path('qwen_qlora_7b'))
    parser.add_argument('--row', type=Path, default=Path('gemini_review/reloaded_qwen'))
    parser.add_argument('--pooled', type=Path, default=Path('push99/post_prob'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/llm99/checkpoints.json'))
    parser.add_argument('--evaluate-full-blend', action='store_true',
                        help='Evaluate the prespecified 20%% blend on all rows if it passed CV')
    args = parser.parse_args()
    train, _, train_path, test_path = run.read_data(args.data_dir)
    train_digest = run.sha_file(train_path)
    mix.checked_inputs(args.row, args.pooled, train_digest, run.sha_file(test_path))
    folds = run.group_folds(train, 2027)
    fit = train.loc[folds != 0].reset_index(drop=True)
    val = train.loc[folds == 0].reset_index(drop=True)
    eval_y = val.label.map(sol.LABEL2ID).to_numpy()
    train_y = fit.label.map(sol.LABEL2ID).to_numpy()
    calibration = val.text.map(family.is_calibration).to_numpy()
    row = family.load_probabilities(args.row/'validation_epoch_2.npz', val.id)
    pooled = family.load_probabilities(args.pooled/'validation_epoch_2.npz', val.id)
    early = load_epoch_one(args.checkpoint, args.row, train_digest, val.id)
    gated = select_posts(val, row)
    gate_rows = np.concatenate([post.index.to_numpy() for post in gated])

    x, groups = family.features(fit)
    vx, vgroups = family.features(val)
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
        random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False).fit(x, train_y)
    np.testing.assert_array_equal(tree.classes_, [0, 1, 2])
    structural = tree.predict_proba(vx)
    prior = family.learn_family_prior(groups, x, train_y)
    probability_sources = {
        'baseline': pooled,
        'early20_gated': combine(early, pooled, gate_rows),
        'early20_all_diagnostic': combine(early, pooled, np.arange(len(val))),
    }
    prepared = {name: family.prepare_posts(vgroups, vx, probs, structural, prior)
                for name, probs in probability_sources.items()}
    cv = {name: mix.crossfit(posts, val, eval_y, calibration, 'fixed_half')
          for name, posts in prepared.items()}
    candidate = 'early20_all_diagnostic' if args.evaluate_full_blend else 'early20_gated'
    passed_cv = cv[candidate]['macro_f1'] - cv['baseline']['macro_f1'] >= mix.MINIMUM_GAIN
    report = {
        'seed': 42,
        'calibration_rows': int(calibration.sum()),
        'gated_posts': len(gated),
        'gated_rows': len(gate_rows),
        'gated_calibration_rows': int(calibration[gate_rows].sum()),
        'epoch1_weight': .2,
        'calibration_cv': cv,
        'evaluation_candidate': candidate,
        'passed_cv': bool(passed_cv),
        'evaluation': None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run.atomic_json(args.output, report)
    if passed_cv:
        evaluation, predictions = {}, {}
        for name in ('baseline', candidate):
            posts = prepared[name]
            weights = family.fit_weights([p for p in posts if calibration[p[0][0]]], eval_y)
            preds = family.predict_posts(posts, weights, len(val))
            evaluation[name] = family.metrics(eval_y, preds, ~calibration)
            predictions[name] = preds
        baseline_correct = predictions['baseline'] == eval_y
        candidate_correct = predictions[candidate] == eval_y
        evaluation['fixed_rows'] = int((~calibration & ~baseline_correct & candidate_correct).sum())
        evaluation['new_errors'] = int((~calibration & baseline_correct & ~candidate_correct).sum())
        rows_by_post = [p[0] for p in prepared['baseline'] if not calibration[p[0][0]]]
        evaluation['delta_bootstrap_95'] = family.paired_interval(
            rows_by_post, eval_y, predictions[candidate], predictions['baseline'])
        report['evaluation'] = evaluation
        run.atomic_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
