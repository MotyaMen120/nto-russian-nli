"""Select the least certain multi-claim posts according to the standard family decoder."""

import argparse
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import softmax

import qwen_family as family
import run_solution as run
import solution as sol


def prepare_gate(data_dir, probability_dir, output):
    train, test, tr, te = run.read_data(data_dir)
    fit_mask = run.group_folds(train, 2027) != 0
    fit = train.loc[fit_mask].reset_index(drop=True)
    validation = train.loc[~fit_mask].reset_index(drop=True)
    y_train = fit.label.map(sol.LABEL2ID).to_numpy()
    y_val = validation.label.map(sol.LABEL2ID).to_numpy()
    x, groups = family.features(fit)
    tree = CatBoostClassifier(iterations=650, depth=4, learning_rate=.04, l2_leaf_reg=10,
        random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False).fit(x, y_train)
    prior = family.learn_family_prior(groups, x, y_train)
    gate = {'train_sha': run.sha_file(tr), 'test_sha': run.sha_file(te)}
    for name, frame in [('validation_epoch_2', validation), ('test_predictions', test)]:
        numeric, groups = family.features(frame)
        qwen = family.load_probabilities(probability_dir/(name+'.npz'), frame.id)
        posts = family.prepare_posts(groups, numeric, qwen, tree.predict_proba(numeric), prior)
        if name == 'validation_epoch_2':
            weights = family.fit_weights([p for p in posts if family.is_calibration(frame.text.iloc[p[0][0]])], y_val)
        ranked = []
        for rows, scores, offset in posts:
            if len(rows) < 2:
                continue
            posterior = softmax(scores @ weights + offset)
            assignments = family.assignments(len(rows))
            mode = assignments[posterior.argmax()]
            uncertainty = float((posterior @ (assignments != mode)).max())
            ranked.append((-uncertainty, min(frame.id.iloc[rows])))
        ranked.sort()
        gate[name] = [row_id for _, row_id in ranked[:int(np.ceil(.1 * len(ranked)))]]
    run.atomic_json(output, gate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--probabilities', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare_gate(args.data_dir, args.probabilities, args.output)
