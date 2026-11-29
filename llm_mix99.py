"""Compare ways to weight cached row and post Qwen scores without new inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupKFold

import qwen_family as family
import run_solution as run
import solution as sol


CONFIGURATIONS = ('fixed_half', 'fixed_quarter', 'confidence', 'learned')
MINIMUM_GAIN = .0005


def scores_to_posterior(row, pooled):
    """Reverse the 50/50 log pool up to the class-independent log normalizer."""
    row_log = np.log(np.clip(row.astype(np.float64), 1e-12, 1))
    pool_log = np.log(np.clip(pooled.astype(np.float64), 1e-30, 1))
    post_log = 2 * pool_log - row_log
    post_log -= logsumexp(post_log, axis=1, keepdims=True)
    return row_log, post_log


def weighted_probabilities(row, pooled, configuration):
    if configuration == 'fixed_half':
        return pooled
    changed = np.any(row != pooled, axis=1)
    row_log, post_log = scores_to_posterior(row[changed], pooled[changed])
    if configuration == 'fixed_quarter':
        fraction = .25
    elif configuration == 'confidence':
        def margin(log_prob):
            ordered = np.sort(log_prob, axis=1)
            return ordered[:, -1] - ordered[:, -2]

        # Bound the gate so confidence can adjust each branch by at most 25 points.
        fraction = .5 + .25 * np.tanh((margin(post_log) - margin(row_log)) / 2)
        fraction = fraction[:, None]
    else:
        raise ValueError(f'Unknown fixed mixture {configuration}')
    output = row.copy()
    output[changed] = softmax(row_log * (1 - fraction) + post_log * fraction, axis=1)
    return output


def prepare(groups, features, row_prob, pooled_prob, structural, prior, configuration):
    if configuration != 'learned':
        probabilities = weighted_probabilities(row_prob, pooled_prob, configuration)
        return family.prepare_posts(groups, features, probabilities, structural, prior)
    row = family.prepare_posts(groups, features, row_prob, structural, prior)
    pooled = family.prepare_posts(groups, features, pooled_prob, structural, prior)
    result = []
    for (indices, matrix, offset), (_, pooled_matrix, _) in zip(row, pooled):
        shift = pooled_matrix[:, 0] - matrix[:, 0]
        result.append((indices, np.column_stack((matrix, shift)), offset))
    return result


def fit_weights(posts, labels, configuration):
    if configuration != 'learned':
        return family.fit_weights(posts, labels)

    center = np.array([.5, .7, .7, .5])
    targets = [np.ravel_multi_index(tuple(labels[rows]), (3,) * len(rows))
               for rows, _, _ in posts]
    coefficient_bound = np.array([2., 0, 0, -1.])

    def objective(weight):
        loss = 0.
        gradient = np.zeros(4)
        for (_, scores, offset), target in zip(posts, targets):
            logit = scores @ weight + offset
            loss += logsumexp(logit) - logit[target]
            gradient += softmax(logit) @ scores - scores[target]
        delta = weight[:3] - center[:3]
        disagreement = weight[0] - weight[3]
        loss = loss / len(posts) + .025 * (delta @ delta) + .25 * disagreement**2
        gradient /= len(posts)
        gradient[:3] += .05 * delta
        gradient[[0, 3]] += .5 * disagreement * np.array([1, -1])
        return loss, gradient

    # At fourth weight = first weight, the model equals the archived 50/50 scorer.
    # The linear constraint limits the implied post mixture to the interval [0, 1].
    result = minimize(objective, center, jac=True, method='SLSQP',
                      bounds=[(.05, 4)] * 3 + [(0, 8)],
                      constraints=[{'type': 'ineq', 'fun': lambda w: w @ coefficient_bound,
                                    'jac': lambda w: coefficient_bound}],
                      options={'ftol': 1e-10, 'maxiter': 200})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def crossfit(prepared, val, labels, calibration, configuration):
    rows_calibration = np.flatnonzero(calibration)
    folds = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = np.full(len(val), -1, dtype=int)
    scores = []
    held_out_losses = []
    for train, test in folds.split(rows_calibration, groups=val.text.iloc[rows_calibration]):
        fit_rows = set(rows_calibration[train])
        eval_rows = set(rows_calibration[test])
        train_posts = [p for p in prepared if p[0][0] in fit_rows]
        eval_posts = [p for p in prepared if p[0][0] in eval_rows]
        weights = fit_weights(train_posts, labels, configuration)
        prediction = family.predict_posts(prepared, weights, len(val))
        predictions[rows_calibration[test]] = prediction[rows_calibration[test]]
        scores.append(family.metrics(labels, prediction, np.isin(np.arange(len(val)), list(eval_rows))))
        for rows, matrix, offset in eval_posts:
            logits = matrix @ weights + offset
            target = np.ravel_multi_index(tuple(labels[rows]), (3,) * len(rows))
            held_out_losses.append(float(logsumexp(logits) - logits[target]))
    if (predictions[calibration] < 0).any():
        raise RuntimeError('Missing cross-fitted calibration predictions')
    result = family.metrics(labels, predictions, calibration)
    result['mean_post_nll'] = float(np.mean(held_out_losses))
    result['folds'] = scores
    return result


def checked_inputs(row_dir, pooled_dir, train_digest, test_digest):
    for folder in (row_dir, pooled_dir):
        metadata = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        if metadata['train_sha'] != train_digest or metadata['test_sha'] != test_digest:
            raise ValueError(f'Probability metadata disagrees with dataset: {folder}')
        if metadata['epochs'][-1]['epoch'] != 2:
            raise ValueError(f'Expected epoch 2 Qwen outputs in {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--row', type=Path, default=Path('gemini_review/reloaded_qwen'))
    parser.add_argument('--pooled', type=Path, default=Path('push99/post_prob'))
    parser.add_argument('--reference', type=Path, default=Path('push99/post_candidate'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/llm99'))
    args = parser.parse_args()
    train, test, train_path, test_path = run.read_data(args.data_dir)
    checked_inputs(args.row, args.pooled, run.sha_file(train_path), run.sha_file(test_path))
    groups = run.group_folds(train, 2027)
    fit = train.loc[groups != 0].reset_index(drop=True)
    val = train.loc[groups == 0].reset_index(drop=True)
    fit_labels = fit.label.map(sol.LABEL2ID).to_numpy()
    labels = val.label.map(sol.LABEL2ID).to_numpy()
    calibration = val.text.map(family.is_calibration).to_numpy()
    eval_mask = ~calibration
    row = family.load_probabilities(args.row/'validation_epoch_2.npz', val.id)
    pooled = family.load_probabilities(args.pooled/'validation_epoch_2.npz', val.id)
    fit_numeric, fit_groups = family.features(fit)
    val_numeric, val_groups = family.features(val)
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
        random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
    tree.fit(fit_numeric, fit_labels)
    np.testing.assert_array_equal(tree.classes_, [0, 1, 2])
    structural = tree.predict_proba(val_numeric)
    prior = family.learn_family_prior(fit_groups, fit_numeric, fit_labels)
    preparations, cv = {}, {}
    for name in CONFIGURATIONS:
        prepared = prepare(val_groups, val_numeric, row, pooled, structural, prior, name)
        preparations[name] = prepared
        cv[name] = crossfit(prepared, val, labels, calibration, name)

    base = 'fixed_half'
    finalists = [name for name in CONFIGURATIONS[1:]
                 if cv[name]['macro_f1'] >= cv[base]['macro_f1'] + MINIMUM_GAIN]
    selected = min(finalists, key=lambda name: (-cv[name]['macro_f1'], cv[name]['mean_post_nll']),
                   default=base)
    report = {'baseline': base, 'selected_before_evaluation': selected,
              'cv_method': '5-fold GroupKFold on 518 calibration rows only',
              'selection': 'Require 0.05 Macro-F1 points over baseline on calibration CV',
              'calibration_crossfit': cv}
    args.output.mkdir(parents=True, exist_ok=True)
    run.atomic_json(args.output/'prespecified_selection.json', report)

    weights, final_pred = {}, {}
    for name in dict.fromkeys([base, selected]):
        prepared = preparations[name]
        weights[name] = fit_weights([p for p in prepared if calibration[p[0][0]]], labels, name)
        final_pred[name] = family.predict_posts(prepared, weights[name], len(val))
    with np.load(args.reference/'validation.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'], val.id.to_numpy(dtype=str))
        np.testing.assert_array_equal(saved['true'], labels)
        np.testing.assert_array_equal(saved['family_model'], final_pred[base])
    report['evaluation'] = {name: family.metrics(labels, prediction, eval_mask)
                            for name, prediction in final_pred.items()}
    report['weights'] = {name: value.tolist() for name, value in weights.items()}
    report['selected_fixes'] = int((eval_mask & (final_pred[base] != labels)
                                   & (final_pred[selected] == labels)).sum())
    report['selected_new_errors'] = int((eval_mask & (final_pred[base] == labels)
                                         & (final_pred[selected] != labels)).sum())
    report['delta_bootstrap_95'] = family.paired_interval(
        [p[0] for p in preparations[base] if eval_mask[p[0][0]]],
        labels, final_pred[selected], final_pred[base])
    gain = report['evaluation'][selected]['macro_f1'] - report['evaluation'][base]['macro_f1']
    report['passed'] = bool(gain >= MINIMUM_GAIN)
    report['evaluation_selected_gate_rows'] = int((eval_mask & (row != pooled).any(axis=1)).sum())
    report['evaluation_errors_on_gate_rows'] = int((eval_mask & (row != pooled).any(axis=1)
                                                    & (final_pred[base] != labels)).sum())
    if selected == 'learned':
        report['selected_implied_tta_weight'] = float(weights[selected][3] / (2 * weights[selected][0]))
    if selected != base:
        test_row = family.load_probabilities(args.row/'test_predictions.npz', test.id)
        test_pooled = family.load_probabilities(args.pooled/'test_predictions.npz', test.id)
        test_numeric, test_groups = family.features(test)
        test_structural = tree.predict_proba(test_numeric)
        test_prepared = prepare(test_groups, test_numeric, test_row, test_pooled,
                                test_structural, prior, selected)
        test_pred = family.predict_posts(test_prepared, weights[selected], len(test))
        submission = pd.DataFrame({'id': test.id, 'label': np.asarray(run.LABELS)[test_pred]})
        run.validate_submission(submission, test)
        destination = args.output/'preselected_candidate.csv'
        submission.to_csv(destination, index=False)
        if (args.reference/'submission_qwen_post_tta.csv').is_file():
            reference = pd.read_csv(args.reference/'submission_qwen_post_tta.csv', dtype={'id': str})
            run.validate_submission(reference, test)
            report['test_changes'] = int((submission.label != reference.set_index('id').loc[test.id, 'label'].to_numpy()).sum())
        report['candidate_sha256'] = run.sha_file(destination)
    run.atomic_json(args.output/'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
