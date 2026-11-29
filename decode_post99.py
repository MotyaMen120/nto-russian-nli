"""Compare learned post label counts and smoothed family priors on fixed Qwen predictions."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

import qwen_family as family
import run_solution as run
import solution as sol


@lru_cache(maxsize=6)
def count_codes(size):
    choices = family.assignments(size)
    return (choices == 0).sum(1) * 49 + (choices == 1).sum(1) * 7 + (choices == 2).sum(1)


def signature(group, features):
    return tuple(sorted(kind for kind, _ in family.families(group, features)))


def label_counts(groups, features, labels):
    result = defaultdict(lambda: np.zeros(343))
    for group in groups:
        counts = np.bincount(labels[group[0]], minlength=3)
        code = int(counts @ [49, 7, 1])
        result[signature(group, features)][code] += 1
    return result


def smoothed_priors(priors):
    output = {}
    for kind, logs in priors.items():
        size = {'single': 1, 'minimal': 2, 'other_pair': 2, 'triple': 3}[kind]
        p = np.exp(logs).reshape((3,) * size)
        independent = 1.
        for i in range(size):
            marginals = p.sum(axis=tuple(j for j in range(size) if i != j))
            independent = independent * marginals.reshape(tuple(3 if i == j else 1 for j in range(size)))
        output[kind] = np.log(.85 * p + .15 * independent).ravel()
    return output


def count_corrections(prepared, groups, features, fit_counts):
    cache = {}
    output = []
    for (rows, scores, offset), group in zip(prepared, groups):
        shape = signature(group, features)
        codes = count_codes(len(rows))
        if shape not in cache:
            # Compare train frequencies to the baseline family prior under the same post cap.
            expected = np.bincount(codes, weights=softmax(scores[:, 2] + offset), minlength=343)
            observed = fit_counts.get(shape, np.zeros(343))
            posterior = (observed + 25 * expected) / (observed.sum() + 25)
            cache[shape] = np.clip(np.log(np.maximum(posterior, 1e-14)) -
                                   np.log(np.maximum(expected, 1e-14)), -2., 2.)
        output.append((rows, np.column_stack((scores, cache[shape][codes])), offset))
    return output


def separated_scores(prepared, groups, features, probabilities, priors):
    row_parts = []
    for p in probabilities:
        values = np.log(np.clip(p, 1e-10, 1))
        stated = np.logaddexp(values[:, 0], values[:, 2])
        mention = np.column_stack((stated, values[:, 1], stated))
        row_parts.extend((mention, values - mention))
    mention_priors = {}
    for kind, logs in priors.items():
        size = {'single': 1, 'minimal': 2, 'other_pair': 2, 'triple': 3}[kind]
        patterns = family.assignments(size)
        mask = (patterns == 1) @ (2 ** np.arange(size))
        mass = np.bincount(mask, weights=np.exp(logs), minlength=2**size)
        mention_priors[kind] = np.log(mass[mask])
    model_parts, all_parts = [], []
    for (rows, scores, offset), group in zip(prepared, groups):
        choices = family.assignments(len(rows))
        channels = [part[rows][np.arange(len(rows)), choices].sum(1) for part in row_parts]
        mention = np.zeros(len(choices))
        for kind, nodes in family.families(group, features):
            lookup = np.ravel_multi_index(choices[:, nodes].T, (3,) * len(nodes))
            mention += mention_priors[kind][lookup]
        model_parts.append((rows, np.column_stack((*channels, scores[:, 2])), offset))
        all_parts.append((rows, np.column_stack((*channels, mention, scores[:, 2]-mention)), offset))
    return model_parts, all_parts


def family_features(groups, features):
    batches = {2: [], 3: []}
    for group_index, group in enumerate(groups):
        rows, _, similarities = group
        for kind, nodes in family.families(group, features):
            if len(nodes) == 1:
                continue
            values = features[np.asarray(rows)[nodes]]
            similarity = similarities[np.ix_(nodes, nodes)][np.triu_indices(len(nodes), k=1)]
            summaries = np.r_[values.min(0), values.max(0), similarity.min(),
                              similarity.max(), similarity.mean(), kind == 'minimal']
            batches[len(nodes)].append((group_index, kind, nodes, summaries))
    return batches


def fit_count_models(groups, features, labels):
    models = {}
    for size, batch in family_features(groups, features).items():
        targets = []
        for group_index, _, nodes, _ in batch:
            rows = np.asarray(groups[group_index][0])[nodes]
            counts = np.bincount(labels[rows], minlength=3)
            targets.append(int(counts @ [49, 7, 1]))
        model = CatBoostClassifier(iterations=300, depth=4, learning_rate=.035, l2_leaf_reg=12,
            random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
        model.fit(np.stack([entry[3] for entry in batch]), targets)
        models[size] = model
    return models


def learned_family_counts(prepared, groups, features, priors, models):
    scores = [np.zeros(len(matrix)) for _, matrix, _ in prepared]
    for size, batch in family_features(groups, features).items():
        model = models[size]
        predicted = model.predict_proba(np.stack([entry[3] for entry in batch]))
        distribution = {kind: np.bincount(count_codes(size), weights=np.exp(logs), minlength=343)
                        for kind, logs in priors.items() if len(logs) == 3**size}
        for (group_index, kind, nodes, _), p in zip(batch, predicted):
            baseline = distribution[kind]
            conditioned = .5 * baseline.copy()
            conditioned[model.classes_.astype(int)] += .5 * p
            choices = family.assignments(len(prepared[group_index][0]))[:, nodes]
            local = np.ravel_multi_index(choices.T, (3,) * size)
            codes = count_codes(size)[local]
            correction = np.log(conditioned[codes] / baseline[codes])
            scores[group_index] += np.clip(correction, -2., 2.)
    return [(rows, np.column_stack((matrix, increment)), offset)
            for (rows, matrix, offset), increment in zip(prepared, scores)]


def fit(posts, truth):
    channels = posts[0][1].shape[1]
    if channels == 3:
        return family.fit_weights(posts, truth)
    center = np.array({4: [.5, .7, .7, .15], 5: [.5, .5, .7, .7, .7],
                       6: [.5, .5, .7, .7, .7, .7]}[channels])
    paired = list(range(0, channels-1, 2)) if channels > 4 else []
    bounds = [(.05, 4.)] * channels if channels > 4 else [(.05, 4.)] * 3 + [(0., 2.)]
    targets = [np.ravel_multi_index(tuple(truth[rows]), (3,) * len(rows)) for rows, _, _ in posts]

    def objective(weights):
        loss, gradient = 0., np.zeros(channels)
        for (_, scores, offset), actual in zip(posts, targets):
            logits = scores @ weights + offset
            loss += logsumexp(logits) - logits[actual]
            gradient += softmax(logits) @ scores - scores[actual]
        delta = weights - center
        loss = loss / len(posts) + .025 * delta @ delta
        gradient = gradient / len(posts) + .05 * delta
        for i in paired:
            difference = weights[i] - weights[i+1]
            loss += .04 * difference**2
            gradient[i] += .08 * difference
            gradient[i+1] -= .08 * difference
        return loss, gradient

    result = minimize(objective, center, jac=True, method='L-BFGS-B', bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def crossfit(posts, labels, splits):
    prediction = np.full(len(labels), -1)
    nll = []
    for fold in range(4):
        fit_posts = [p for p in posts if splits[p[0][0]] != fold]
        weights = fit(fit_posts, labels)
        for rows, scores, offset in posts:
            if splits[rows[0]] != fold:
                continue
            logits = scores @ weights + offset
            prediction[rows] = family.assignments(len(rows))[logits.argmax()]
            actual = np.ravel_multi_index(tuple(labels[rows]), (3,) * len(rows))
            nll.append(logsumexp(logits) - logits[actual])
    return family.metrics(labels, prediction, splits >= 0), float(np.mean(nll))


def solve(data_dir, probability_dir, output, fixed):
    train, test, _, _ = run.read_data(data_dir)
    fold = run.group_folds(train, 2027)
    fit_rows = train.loc[fold != 0].reset_index(drop=True)
    val = train.loc[fold == 0].reset_index(drop=True)
    x, groups = family.features(fit_rows)
    y = fit_rows.label.map(sol.LABEL2ID).to_numpy()
    truth = val.label.map(sol.LABEL2ID).to_numpy()
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
                              random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
    tree.fit(x, y)
    priors = family.learn_family_prior(groups, x, y)
    alternative = smoothed_priors(priors)
    fit_counts = label_counts(groups, x, y)
    count_models = fit_count_models(groups, x, y)

    def prepare(frame, filename):
        values, groups = family.features(frame)
        qwen = family.load_probabilities(probability_dir / filename, frame.id)
        tree_probs = tree.predict_proba(values)
        base = family.prepare_posts(groups, values, qwen, tree_probs, priors)
        smooth = family.prepare_posts(groups, values, qwen, tree_probs, alternative)
        split, split_prior = separated_scores(base, groups, values, (qwen, tree_probs), priors)
        return {'baseline': base, 'smoothed_family': smooth,
                'post_counts': count_corrections(base, groups, values, fit_counts),
                'counts_and_smoothing': count_corrections(smooth, groups, values, fit_counts),
                'split_nli': split, 'split_nli_and_prior': split_prior,
                'conditional_family': learned_family_counts(base, groups, values, priors, count_models)}

    candidates = prepare(val, 'validation_epoch_2.npz')
    calibration = val.text.map(family.is_calibration).to_numpy()
    fold_id = val.text.map(lambda post: hashlib.sha256(('audit:' + post).encode()).digest()[0] % 4).to_numpy()
    fold_id = np.where(calibration, fold_id, -1)
    training = {name: [p for p in posts if calibration[p[0][0]]] for name, posts in candidates.items()}
    cv = {name: crossfit(posts, truth, fold_id) for name, posts in training.items()}
    chosen = fixed or min(cv, key=lambda name: (-cv[name][0]['macro_f1'], cv[name][1], name != 'baseline'))
    weights = fit(training[chosen], truth)
    base_weights = fit(training['baseline'], truth)
    predicted = family.predict_posts(candidates[chosen], weights, len(val))
    base = family.predict_posts(candidates['baseline'], base_weights, len(val))
    test_posts = prepare(test, 'test_predictions.npz')
    answer = family.predict_posts(test_posts[chosen], weights, len(test))
    test_base = family.predict_posts(test_posts['baseline'], base_weights, len(test))
    submission = pd.DataFrame({'id': test.id, 'label': np.asarray(run.LABELS)[answer]})
    run.validate_submission(submission, test)
    output.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output/'submission_post_counts.csv', index=False)
    report = {'selected': chosen, 'weights': weights.tolist(), 'test_changes': int((test_base != answer).sum()),
              'calibration_crossfit': {name: {'nll': nll, **scores} for name, (scores, nll) in cv.items()}}
    mask = ~calibration
    report['evaluation'] = {
        'baseline': family.metrics(truth, base, mask), 'candidate': family.metrics(truth, predicted, mask),
        'fixed': int(((base != truth) & (predicted == truth) & mask).sum()),
        'introduced': int(((base == truth) & (predicted != truth) & mask).sum()),
        'delta_interval': family.paired_interval(
            [rows for rows, _, _ in candidates[chosen] if mask[rows[0]]], truth, predicted, base)}
    run.atomic_json(output / 'report.json', report)
    run.atomic_npz(output / 'evaluation.npz', ids=val.id.to_numpy(dtype=str),
                   true=truth, baseline=base, candidate=predicted, calibration=calibration)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--probabilities', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixed', choices=['baseline','smoothed_family','post_counts','counts_and_smoothing',
                                           'split_nli','split_nli_and_prior','conditional_family'])
    args = parser.parse_args()
    solve(args.data_dir, args.probabilities, args.output, args.fixed)
