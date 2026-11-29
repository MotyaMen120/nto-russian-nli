"""Test whether the compact encoder helps specifically where Qwen and CatBoost disagree."""

import argparse
import hashlib
import json
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from blend_encoder99 import align_encoder
from push_family import fit_coefficients
import qwen_family as family
import run_solution as run
import solution as sol


RECIPES = {'baseline': [0, 1, 2], 'agreement': [0, 1, 2, 3],
           'disagreement': [0, 1, 2, 4], 'both': [0, 1, 2, 3, 4]}


def expert_posts(base, qwen, tree, encoder):
    logits = np.log(np.clip(encoder, 1e-10, 1.0))
    # Only relative logits matter. Bound the contribution of an individual row.
    logits = np.clip(logits - logits.max(1, keepdims=True), -4., 0.)
    q_label = qwen.argmax(1)
    enc_label = encoder.argmax(1)
    same = q_label == enc_label
    agree = np.zeros_like(logits)
    agree[np.arange(len(agree)), q_label] = encoder.max(1) * same
    disagree = logits * (q_label != tree.argmax(1))[:, None]
    output = []
    for rows, scores, penalty in base:
        choices = family.assignments(len(rows))
        positions = np.arange(len(rows))
        new = [values[rows][positions, choices].sum(1) for values in (agree, disagree)]
        scores = np.column_stack((scores, *new, np.zeros((len(choices), 3))))
        output.append((rows, scores, penalty))
    return output


def crossfit(posts, y, calibration, partitions):
    reports = {}
    for name, cols in RECIPES.items():
        predictions = np.full(len(y), -1)
        losses = []
        for k in range(4):
            w = fit_coefficients([p for p in posts if calibration[p[0][0]] and partitions[p[0][0]] != k], y, cols)
            for rows, matrix, offset in posts:
                if calibration[rows[0]] and partitions[rows[0]] == k:
                    logits = matrix @ w + offset
                    predictions[rows] = family.assignments(len(rows))[logits.argmax()]
                    gold = np.ravel_multi_index(tuple(y[rows]), (3,)*len(rows))
                    losses.append(logsumexp(logits) - logits[gold])
        assert np.all(predictions[calibration] >= 0)
        reports[name] = {**family.metrics(y, predictions, calibration), 'nll': float(np.mean(losses))}
    return reports


def solve(args):
    train, test, tr, te = run.read_data(args.data_dir)
    qwen_manifest = json.loads((args.qwen_dir/'metrics.json').read_text(encoding='utf-8'))
    encoder_manifest = json.loads((args.encoder_dir/'manifest.json').read_text(encoding='utf-8'))
    for field, file in [('train_sha', tr), ('test_sha', te)]:
        if any(meta[field] != run.sha_file(file) for meta in (qwen_manifest, encoder_manifest)):
            raise ValueError('Input data signatures differ')
    if encoder_manifest['seed'] != 2027:
        raise ValueError('Encoder was trained on a different held-out split')
    fold = run.group_folds(train, 2027)
    fit = train.loc[fold != 0].reset_index(drop=True)
    val = train.loc[fold == 0].reset_index(drop=True)
    truth = val.label.map(sol.LABEL2ID).to_numpy()
    y = fit.label.map(sol.LABEL2ID).to_numpy()
    x, groups = family.features(fit)
    priors = family.learn_family_prior(groups, x, y)
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
        random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False).fit(x, y)

    def prepare(data, filename, split):
        values, groups = family.features(data)
        qwen = family.load_probabilities(args.qwen_dir / filename, data.id)
        encoder = align_encoder(args.encoder_dir/'fold_0.npz', split, data.id)
        structural = tree.predict_proba(values)
        base = family.prepare_posts(groups, values, qwen, structural, priors)
        return expert_posts(base, qwen, structural, encoder)

    posts = prepare(val, 'validation_epoch_2.npz', 'val')
    calibration = val.text.map(family.is_calibration).to_numpy()
    folds = val.text.map(lambda post: hashlib.sha256(('audit:' + post).encode()).digest()[0] % 4).to_numpy()
    results = crossfit(posts, truth, calibration, folds)
    improved = [name for name in RECIPES if results[name]['macro_f1'] > results['baseline']['macro_f1'] + .0005]
    selected = min(improved, key=lambda name: (-results[name]['macro_f1'], results[name]['nll'])) if improved else 'baseline'
    fit_posts = [p for p in posts if calibration[p[0][0]]]
    w = fit_coefficients(fit_posts, truth, RECIPES[selected])
    reference = fit_coefficients(fit_posts, truth, RECIPES['baseline'])
    base = family.predict_posts(posts, reference, len(val))
    pred = family.predict_posts(posts, w, len(val))
    mask = ~calibration
    before, after = (family.metrics(truth, p, mask) for p in (base, pred))
    report = {'selected': selected, 'calibration': results, 'baseline_eval': before, 'eval': after,
              'weights': w.tolist(), 'fixed': int(((base != truth) & (pred == truth) & mask).sum()),
              'introduced': int(((base == truth) & (pred != truth) & mask).sum()),
              'interval': family.paired_interval([r for r, _, _ in posts if mask[r[0]]], truth, pred, base)}
    args.output.mkdir(parents=True, exist_ok=True)
    if after['macro_f1'] > before['macro_f1'] + .0005:
        test_posts = prepare(test, 'test_predictions.npz', 'test')
        labels = family.predict_posts(test_posts, w, len(test))
        original = family.predict_posts(test_posts, reference, len(test))
        submission = pd.DataFrame({'id': test.id, 'label': np.asarray(run.LABELS)[labels]})
        run.validate_submission(submission, test)
        submission.to_csv(args.output/'submission_expert99.csv', index=False)
        report['test_changes'] = int((labels != original).sum())
    run.atomic_json(args.output/'report.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--qwen-dir', type=Path, default=Path('push99/post_prob'))
    parser.add_argument('--encoder-dir', type=Path, default=Path('artifacts/encoder99'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/expert99'))
    solve(parser.parse_args())
