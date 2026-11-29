"""Nested-CV Temperature Calibration + Multi-Model Log-Logit Blending + Grandmaster 3^n Decoder.

Поддерживает любое число фолдов (--n-folds 3 или 5) и любое число моделей (--runs dir1 dir2 ...),
обученных через reproduce_99.py (например, Qwen2.5-7B + Qwen3-8B + Gemma-2-9B).

Пример:
    python ensemble_decode_994.py --n-folds 3 --runs runs/reproduce_qwen_3f runs/reproduce_qwen3_3f --output submission_993.csv
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

import reproduce_99 as rep
import solution as sol


def fit_temperature(logits, y):
    rows = np.arange(len(y))

    def nll(log_t):
        scaled = logits / np.exp(log_t)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[rows, y])) + 0.005 * (log_t ** 2)

    res = minimize_scalar(nll, bounds=(np.log(0.25), np.log(4.0)), method='bounded')
    return float(np.exp(res.x))


def calibrate_oof_and_test(oof_logits, test_logits, y, folds, n_folds):
    oof_cal = np.zeros_like(oof_logits, dtype=np.float64)
    for f in range(n_folds):
        tr = (folds != f)
        va = (folds == f)
        t_f = fit_temperature(oof_logits[tr], y[tr])
        oof_cal[va] = softmax(oof_logits[va] / t_f, axis=1)
    t_full = fit_temperature(oof_logits, y)
    test_cal = softmax(test_logits / t_full, axis=1)
    return oof_cal, test_cal, t_full


def find_blend_weights(oof_list, y, mask):
    m = len(oof_list)
    if m == 1:
        return np.array([1.0])
    log_oofs = [np.log(np.clip(p[mask], 1e-10, 1.0)) for p in oof_list]
    rng = np.random.RandomState(42)
    cands = [np.eye(m)[i] for i in range(m)] + [np.ones(m) / m]
    for _ in range(600):
        cands.append(rng.dirichlet(np.ones(m)))
    best_w, best_nll = cands[0], 1e9
    rows = np.arange(mask.sum())
    y_m = y[mask]
    for w in cands:
        bl = sum(w[i] * log_oofs[i] for i in range(m))
        nll = float(np.mean(logsumexp(bl, axis=1) - bl[rows, y_m]))
        if nll < best_nll:
            best_nll, best_w = nll, w
    return best_w


def blend_probs(prob_list, weights):
    bl_log = sum(weights[i] * np.log(np.clip(prob_list[i], 1e-10, 1.0)) for i in range(len(prob_list)))
    return softmax(bl_log, axis=1)


def decode_3n_gm(
    probs,
    post_groups,
    X_v3,
    fam2_pen=3.5,
    fam3_pen=4.0,
    hub_n_pen=0.8,
    third_s_pen=0.5,
    post_cap2_pen=8.0,
    post5_min1_pen=2.0,
    class_bias=(0.0, 0.0, 0.0),
):
    preds = np.zeros(len(probs), dtype=int)
    log_p = np.log(np.clip(probs, 1e-7, 1.0)) + np.array(class_bias).reshape(1, 3)

    for idxs, clusters, sim_mat in post_groups:
        n = len(idxs)
        if n == 1:
            preds[idxs[0]] = int(np.argmax(log_p[idxs[0]]))
            continue

        grids = np.meshgrid(*([[0, 1, 2]] * n), indexing='ij')
        assigns = np.stack([g.ravel() for g in grids], axis=1)
        scores = np.zeros(assigns.shape[0], dtype=np.float64)
        for i in range(n):
            scores += log_p[idxs[i], assigns[:, i]]

        for cl in clusters:
            if len(cl) == 2:
                u, v = cl
                r_u = idxs[u]
                same = (assigns[:, u] == assigns[:, v])
                same_sc = same & ((assigns[:, u] == 0) | (assigns[:, u] == 2))
                same_nn = same & (assigns[:, u] == 1)
                if X_v3[r_u, 57] > 0.5:
                    scores[same_sc] -= fam2_pen * 1.5
                    scores[same_nn] -= fam2_pen * 0.9
                else:
                    scores[same_sc] -= fam2_pen
                    scores[same_nn] -= 0.5
            elif len(cl) == 3:
                u, v, w = cl
                dups = (
                    (assigns[:, u] == assigns[:, v]).astype(int)
                    + (assigns[:, u] == assigns[:, w]).astype(int)
                    + (assigns[:, v] == assigns[:, w]).astype(int)
                )
                scores -= fam3_pen * dups
                p_list = sorted([(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)], reverse=True)
                _, ab, bb = p_list[0]
                c_third = [x for x in cl if x not in (ab, bb)][0]
                hub = max(cl, key=lambda a: sum(sim_mat[a, b] for b in cl if b != a))
                if hub_n_pen > 0:
                    scores[assigns[:, hub] == 1] -= hub_n_pen
                if third_s_pen > 0:
                    scores[assigns[:, c_third] == 2] -= third_s_pen

        for c in range(3):
            cnt = np.sum(assigns == c, axis=1)
            over = cnt > 2
            scores[over] -= post_cap2_pen * (cnt[over] - 2)
            if n >= 5:
                scores[cnt == 0] -= post5_min1_pen

        best = assigns[np.argmax(scores)]
        for i in range(n):
            preds[idxs[i]] = best[i]
    return preds


def tune_decoder_params(probs, y, groups, X_v3, mask):
    best_f1 = -1.0
    best_cfg = (3.5, 4.0, 0.0, 0.0, 0.0, 0.0)
    for f2 in [2.5, 4.0]:
        for f3 in [3.0, 4.5]:
            for hn, ts in [(0.0, 0.0), (0.8, 0.5), (1.4, 0.9)]:
                for b2 in [-0.40, -0.25, -0.10, 0.0, 0.10]:
                    for b1 in [-0.15, 0.0, 0.15]:
                        pred = decode_3n_gm(
                            probs, groups, X_v3,
                            fam2_pen=f2, fam3_pen=f3, hub_n_pen=hn, third_s_pen=ts,
                            class_bias=(0.0, b1, b2)
                        )
                        f1_v, _ = sol.macro_f1(y[mask], pred[mask])
                        if f1_v > best_f1:
                            best_f1 = f1_v
                            best_cfg = (f2, f3, hn, ts, b1, b2)
    return best_cfg, best_f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, default=Path('submission_993.csv'))
    parser.add_argument('--n-folds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2027)
    args = parser.parse_args()

    tr_path, te_path = rep.find_data(args.data_dir)
    train_df = pd.read_csv(tr_path)
    test_df = pd.read_csv(te_path)
    folds = rep.make_group_folds(train_df, args.n_folds, args.seed)
    y_all = train_df.label.map(rep.LABEL2ID).to_numpy()

    X_tr_v3, _, train_groups, _, _, _ = sol.extract_all_features(train_df)
    X_te_v3, _, test_groups, _, _, _ = sol.extract_all_features(test_df)

    oof_cal_list, test_cal_list = [], []
    for run_dir in args.runs:
        ol = np.load(run_dir / 'oof_logits.npy')
        tl = np.load(run_dir / 'test_logits.npy')
        oc, tc, t_full = calibrate_oof_and_test(ol, tl, y_all, folds, args.n_folds)
        raw_f1, _ = sol.macro_f1(y_all, oc.argmax(1))
        print(f'Модель {run_dir.name}: T={t_full:.3f} | RAW OOF Macro-F1 = {raw_f1*100:.4f} (ошибок: {int((y_all != oc.argmax(1)).sum())})', flush=True)
        oof_cal_list.append(oc)
        test_cal_list.append(tc)

    nested_preds = np.zeros(len(y_all), dtype=int)
    for f in range(args.n_folds):
        tr_m = (folds != f)
        va_m = (folds == f)
        w_f = find_blend_weights(oof_cal_list, y_all, tr_m)
        bl_all = blend_probs(oof_cal_list, w_f)
        f2, f3, hn, ts, b1, b2 = tune_decoder_params(bl_all, y_all, train_groups, X_tr_v3, tr_m)[0]
        dec_all = decode_3n_gm(bl_all, train_groups, X_tr_v3, fam2_pen=f2, fam3_pen=f3, hub_n_pen=hn, third_s_pen=ts, class_bias=(0.0, b1, b2))
        nested_preds[va_m] = dec_all[va_m]

    nf1, nf1s = sol.macro_f1(y_all, nested_preds)
    print(f'\n================================================================')
    print(f'ЧЕСТНЫЙ NESTED {args.n_folds}-FOLD OOF Macro-F1: {nf1*100:.4f}')
    print(f'По классам: C={nf1s[0]*100:.2f}, N={nf1s[1]*100:.2f}, S={nf1s[2]*100:.2f}')
    print(f'Всего ошибок на 6118 строках: {int((y_all != nested_preds).sum())}')
    print(f'================================================================\n', flush=True)

    w_full = find_blend_weights(oof_cal_list, y_all, np.ones(len(y_all), dtype=bool))
    oof_bl = blend_probs(oof_cal_list, w_full)
    test_bl = blend_probs(test_cal_list, w_full)
    (f2, f3, hn, ts, b1, b2), _ = tune_decoder_params(oof_bl, y_all, train_groups, X_tr_v3, np.ones(len(y_all), dtype=bool))
    print(f'Финальные веса: {[round(float(x), 3) for x in w_full]} | Декодер: f2={f2}, f3={f3}, hn={hn}, ts={ts}, bias=(0, {b1}, {b2})')

    test_pred = decode_3n_gm(test_bl, test_groups, X_te_v3, fam2_pen=f2, fam3_pen=f3, hub_n_pen=hn, third_s_pen=ts, class_bias=(0.0, b1, b2))
    sub = pd.DataFrame({'id': test_df['id'], 'label': [rep.ID2LABEL[i] for i in test_pred]})
    rep.validate_submission(sub, test_df)
    sub.to_csv(args.output, index=False)
    print(f'Сохранен валидированный сабмит: {args.output} | {dict(sub["label"].value_counts())}', flush=True)


if __name__ == '__main__':
    main()