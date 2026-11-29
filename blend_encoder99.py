"""Calibrate an aligned compact encoder and Qwen on held-out calibration posts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

import qwen_family as family
import run_solution as run
import solution as sol


FRACTIONS = (0., .05, .10, .20, .35, 1.)


def align_encoder(path, split, ids):
    with np.load(path, allow_pickle=False) as bundle:
        saved_ids = pd.Index(bundle[f'{split}_ids'])
        if not saved_ids.is_unique or set(saved_ids) != set(ids):
            raise ValueError(f'Mismatched {split} IDs for the encoder')
        probabilities = bundle[f'{split}_probs'][saved_ids.get_indexer(ids)]
    if probabilities.shape != (len(ids), 3) or not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError(f'Invalid {split} encoder probabilities')
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-5)
    return probabilities


def log_probabilities(probabilities):
    return np.log(np.clip(probabilities.astype(np.float64), 1e-10, 1.))


def temperature(log_prob, labels):
    rows = np.arange(len(labels))

    def loss(log_temperature):
        scaled = log_prob / np.exp(log_temperature)
        return np.mean(logsumexp(scaled, axis=1) - scaled[rows, labels]) + .01 * log_temperature**2

    fit = minimize_scalar(loss, bounds=(np.log(.25), np.log(4.)), method='bounded')
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(np.exp(fit.x))


def assignment_log_scores(log_prob, groups):
    columns = []
    for rows, _, _ in groups:
        assignments = family.assignments(len(rows))
        coverage = log_prob[np.asarray(rows)]
        columns.append(coverage[np.arange(len(rows)), assignments].sum(1))
    return columns


def mix_posts(base_posts, encoder_scores, fraction, temperatures):
    if fraction == 0.:
        return base_posts
    qwen_t, encoder_t = temperatures
    score_scale = qwen_t / encoder_t
    # Use Qwen's scale so zero encoder weight recovers the existing decoder.
    mixed = []
    for (rows, old_scores, offset), encoder in zip(base_posts, encoder_scores):
        scores = old_scores.copy()
        scores[:, 0] = (1.-fraction) * scores[:, 0] + fraction * score_scale * encoder
        mixed.append((rows, scores, offset))
    return mixed


def post_metrics(posts, labels, weights, mask):
    predictions = np.full(len(labels), -1, dtype=np.int32)
    losses = []
    for rows, scores, offset in posts:
        logits = scores @ weights + offset
        predictions[rows] = family.assignments(len(rows))[logits.argmax()]
        truth = np.ravel_multi_index(tuple(labels[rows]), (3,) * len(rows))
        losses.append(logsumexp(logits) - logits[truth])
    if (predictions[mask] < 0).any():
        raise ValueError('Missing predictions in calibration partition')
    return predictions, losses


def compare_fractions(base, encoder_scores, qwen_log_probs, encoder_log_probs, true, text, calibration):
    split = text.map(lambda s: hashlib.sha256(('audit:' + s).encode()).digest()[0] % 4).to_numpy()
    results = {alpha: np.full(len(true), -1, dtype=np.int32) for alpha in FRACTIONS}
    losses = {alpha: [] for alpha in FRACTIONS}
    temperatures = []
    for fold in range(4):
        fit_mask = calibration & (split != fold)
        score_mask = calibration & (split == fold)
        temp = (temperature(qwen_log_probs[fit_mask], true[fit_mask]),
                temperature(encoder_log_probs[fit_mask], true[fit_mask]))
        temperatures.append(temp)
        for alpha in FRACTIONS:
            mixed = mix_posts(base, encoder_scores, alpha, temp)
            fitted = family.fit_weights([p for p in mixed if fit_mask[p[0][0]]], true)
            held = [p for p in mixed if score_mask[p[0][0]]]
            predicted, nll = post_metrics(held, true, fitted, score_mask)
            results[alpha][score_mask] = predicted[score_mask]
            losses[alpha].extend(nll)
    return {
        alpha: {**family.metrics(true, pred, calibration), 'post_nll': float(np.mean(losses[alpha]))}
        for alpha, pred in results.items()
    }, temperatures


def scores(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--qwen-dir', type=Path, default=Path('push99/post_prob'))
    parser.add_argument('--encoder-dir', type=Path, default=Path('artifacts/encoder99'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/encoder_blend99'))
    parser.add_argument('--evaluation-only', action='store_true', help='Skip test prediction assembly')
    args = parser.parse_args()
    train, test, train_path, test_path = run.read_data(args.data_dir)
    qwen_meta = scores(args.qwen_dir/'metrics.json')
    encoder_meta = scores(args.encoder_dir/'manifest.json')
    for field, path in [('train_sha', train_path), ('test_sha', test_path)]:
        sha = run.sha_file(path)
        if qwen_meta[field] != sha or encoder_meta[field] != sha:
            raise ValueError(f'Wrong input SHA for {field}')
    if encoder_meta['seed'] != 2027:
        raise ValueError('Expected the encoder to be trained on the aligned 2027 split')
    length_stats = scores(args.encoder_dir/'input_lengths.json')
    if any(stat['evidence_truncated'] for stat in length_stats.values()):
        raise ValueError('The encoder run removed source evidence')
    fold = run.group_folds(train, 2027)
    fit = train.loc[fold != 0].reset_index(drop=True)
    val = train.loc[fold == 0].reset_index(drop=True)
    labels, true = [frame.label.map(sol.LABEL2ID).to_numpy() for frame in (fit, val)]
    calibration = val.text.map(family.is_calibration).to_numpy()
    encoder_bundle = args.encoder_dir/'fold_0.npz'
    qv = family.load_probabilities(args.qwen_dir/'validation_epoch_2.npz', val.id)
    ev = align_encoder(encoder_bundle, 'val', val.id)

    x, groups = family.features(fit)
    vx, vgroups = family.features(val)
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
                              random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
    tree.fit(x, labels)
    np.testing.assert_array_equal(tree.classes_, [0, 1, 2])
    priors = family.learn_family_prior(groups, x, labels)
    base = family.prepare_posts(vgroups, vx, qv, tree.predict_proba(vx), priors)
    qv_log, ev_log = (log_probabilities(p) for p in (qv, ev))
    enc = assignment_log_scores(ev_log, vgroups)
    cv, cv_temps = compare_fractions(base, enc, qv_log, ev_log, true, val.text, calibration)
    improved = [alpha for alpha in FRACTIONS if cv[alpha]['macro_f1'] > cv[0.]['macro_f1'] + .0005]
    fraction = min(improved, key=lambda alpha: (-cv[alpha]['macro_f1'], cv[alpha]['post_nll'], alpha)) if improved else 0.
    temp = (temperature(qv_log[calibration], true[calibration]), temperature(ev_log[calibration], true[calibration]))
    blended = mix_posts(base, enc, fraction, temp)
    base_weights = family.fit_weights([p for p in base if calibration[p[0][0]]], true)
    weights = family.fit_weights([p for p in blended if calibration[p[0][0]]], true)

    # The variant, temperature scaling and decoder weights are now fixed.
    base_pred = family.predict_posts(base, base_weights, len(val))
    prediction = family.predict_posts(blended, weights, len(val))
    qt = family.load_probabilities(args.qwen_dir/'test_predictions.npz', test.id)
    et = align_encoder(encoder_bundle, 'test', test.id)
    mask = ~calibration
    m_err = ev.argmax(1)[mask] != true[mask]
    q_err = qv.argmax(1)[mask] != true[mask]
    report = {
        'calibration_rows': int(calibration.sum()),
        'evaluation_rows': int(mask.sum()),
        'encoder_rows_matched_by_id': {'holdout': len(val), 'test': len(test)},
        'calibration_crossfit': {str(alpha): result for alpha, result in cv.items()},
        'cv_temperatures_qwen_encoder': cv_temps,
        'selected_fraction': fraction,
        'temperatures_qwen_encoder': temp,
        'joint_weights': weights.tolist(),
        'evaluation': {'baseline': family.metrics(true, base_pred, mask),
                       'blend': family.metrics(true, prediction, mask),
                       'qwen_only': family.metrics(true, qv.argmax(1), mask),
                       'encoder_only': family.metrics(true, ev.argmax(1), mask),
                       'model_error_phi': float(np.corrcoef(q_err, m_err)[0, 1]),
                       'encoder_correct_when_qwen_wrong': int((q_err & ~m_err).sum()),
                       'both_models_wrong': int((q_err & m_err).sum()),
                       'fixed': int(((base_pred != true) & (prediction == true) & mask).sum()),
                       'introduced': int(((base_pred == true) & (prediction != true) & mask).sum()),
                       'delta_interval': family.paired_interval(
                           [rows for rows, _, _ in base if mask[rows[0]]], true, prediction, base_pred)},
        'encoder_lengths': length_stats,
        'encoder_seconds': scores(args.encoder_dir/'timing.json')['seconds_this_invocation'],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    accepted = report['evaluation']['blend']['macro_f1'] > report['evaluation']['baseline']['macro_f1'] + .0005
    report['eligible_for_submission'] = accepted
    report['evaluation_only'] = args.evaluation_only
    if accepted and not args.evaluation_only:
        tt, tgroups = family.features(test)
        base_test = family.prepare_posts(tgroups, tt, qt, tree.predict_proba(tt), priors)
        test_scores = assignment_log_scores(log_probabilities(et), tgroups)
        mixture_test = mix_posts(base_test, test_scores, fraction, temp)
        test_pred = family.predict_posts(mixture_test, weights, len(test))
        reference = family.predict_posts(base_test, base_weights, len(test))
        report['test_changed_rows'] = int((test_pred != reference).sum())
        submission = pd.DataFrame({'id': test.id, 'label': np.asarray(run.LABELS)[test_pred]})
        run.validate_submission(submission, test)
        output_csv = args.output/'submission_qwen_encoder99.csv'
        pending = output_csv.with_suffix('.csv.tmp')
        submission.to_csv(pending, index=False)
        pending.replace(output_csv)
        report['submission_sha256'] = run.sha_file(output_csv)
    run.atomic_json(args.output/'report.json', report)
    run.atomic_npz(args.output/'evaluation.npz', ids=val.id.to_numpy(dtype=str), true=true,
                   calibration=calibration, baseline=base_pred, candidate=prediction)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
