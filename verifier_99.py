"""Offline contextual numeric evidence and its grouped validation."""

import argparse
from collections import Counter
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import qwen_family as family
import run_solution as run
import solution as sol


VALUE = re.compile(r'^__(date|time|pct|dec|num|yrdiff)_(\d+(?:_\d+)*)__$')
YEAR_INTERVAL = re.compile(r'\b(?:за|через|спустя)\s+((?:[\w-]+\s+){1,6})лет\s+(?:до|после)\b')
EVENT_BOUNDARY = re.compile(r'[\r\n]+|(?<=[.!?;]) +|[•📌👉➡⬇⬆🗓]')
FEATURE_NAMES = (
    'value_count', 'global_exact', 'anchored_exact', 'anchored_conflict', 'ungrounded',
    'max_exact', 'max_conflict', 'min_exact', 'nearest_evidence_anchor', 'event_coverage',
    'typed_values', 'typed_anchor_exact', 'typed_anchor_conflict', 'date_time_exact',
    'date_time_conflict', 'year_difference_match', 'year_difference_conflict',
    'bound_match', 'bound_conflict',
)
CLASS_MAP = dict(zip(run.LABELS, range(3)))
RECIPES = ('baseline', 'row', 'pair', 'row_pair', 'exact_pair')


def anchor(word):
    if run.ENTITY_RE.fullmatch(word):
        return word
    if len(word) >= 4 and not word.startswith('__') and word not in sol.CLAIM_META_STEMS:
        return word[:5]
    return None


def values_and_context(stems):
    matches = [(i, VALUE.match(word)) for i, word in enumerate(stems)]
    matches = [(i, match.group(1), tuple(map(int, match.group(2).split('_'))))
               for i, match in matches if match is not None]
    components = set()
    for i, kind, value in matches:
        # The parser emits plain numbers alongside typed dates and times.
        if kind not in ('date', 'time', 'pct', 'dec') or not value:
            continue
        helpers = value if kind == 'time' else value[:1]
        for j in range(max(0, i-1), min(len(stems), i+3)):
            if any(stems[j] == f'__num_{v}__' for v in helpers):
                components.add(j)
    result = []
    for i, kind, value in matches:
        if i in components or kind == 'yrdiff':
            continue
        if kind == 'num' and i and stems[i-1] == f'__yrdiff_{value[0]}__':
            continue
        if kind == 'date' and len(value) == 2:
            day, month = value
            if 1 <= month <= 12 and 0 <= day <= 33:
                corrected = date(2000, month, 1) + timedelta(days=day-1)
                value = corrected.day, corrected.month
        elif kind == 'num' and len(value) == 1 and 1700 <= value[0] <= 2100:
            kind = 'year'
        local = {a for word in stems[max(0,i-5):i+6] if (a := anchor(word))}
        result.append((kind, value, local))
    return result


def event(raw, is_claim=False):
    _, stems = sol.normalize_and_extract_v6(raw, is_claim=is_claim)
    anchors = {a for word in stems if (a := anchor(word))}
    values = values_and_context(stems)
    dates = {value for kind, value, _ in values if kind == 'date'}
    times = tuple(value for kind, value, _ in values if kind == 'time')
    directions = set(stems) & {'__syn_less__', '__syn_more__', '__syn_exact__'}
    return anchors, values, dates, times, directions


def fraction(query, evidence, idf):
    return sum(idf.get(w, 1.) for w in query & evidence) / max(1., sum(idf.get(w, 1.) for w in query))


def numeric_evidence(claim, evidence, idf):
    parts = [event(piece.strip(), is_claim=True) for piece in dict.fromkeys(sol.split_clauses(claim))]
    comparison = []
    schedules = []
    bounds = []
    event_cover = []
    all_keys = {(k, v) for _, numbers, *_ in evidence for k, v, _ in numbers}
    for anchors, values, dates, times, directions in parts:
        cover = [fraction(anchors, e[0], idf) for e in evidence]
        event_cover.append(max(cover, default=0.))
        for i, (_, actual, other_dates, other_times, other_directions) in enumerate(evidence):
            if dates and times and dates & other_dates and other_times:
                schedules.append(float(times == other_times))
            if directions and other_directions and any((ak, av) in {(k,v) for k,v,_ in values} for ak,av,_ in actual):
                bounds.append((cover[i], float(bool(directions & other_directions))))
        for kind, value, local in values:
            found = []
            for i, (_, actual, other_dates, _, _) in enumerate(evidence):
                same_type = [(v, nearby) for k,v,nearby in actual if k == kind]
                if not same_type:
                    continue
                agreement = max(fraction(local, nearby, idf) for _, nearby in same_type)
                strength = .65 * cover[i] + .35 * agreement
                if kind == 'time' and dates and other_dates:
                    strength = .6 * strength + .4 * bool(dates & other_dates)
                at_anchor = any(v == value for v, _ in same_type)
                found.append((strength, at_anchor))
            if found:
                best = max(w for w, _ in found)
                relevant = [(w, exact) for w,exact in found if w >= best-.10]
                match = max((w for w, exact in relevant if exact), default=0.)
                conflict = best if not match else 0.
            else:
                best = match = conflict = 0.
            comparison.append((float((kind,value) in all_keys), match, conflict, best, kind!='num'))

    y_match = y_conflict = 0.
    yr = YEAR_INTERVAL.search(sol.preprocess_emojis_and_symbols(claim))
    if yr:
        years = {v[0] for k,v in all_keys if k=='year'}
        intervals = {a-b for a in years for b in years if a>b}
        _, n = sol.normalize_and_extract_v6(yr.group(1))
        numbers = [int(w[6:-2]) for w in n if w.startswith('__num_') and w[6:-2].isdigit()]
        if intervals and len(numbers)==1:
            y_match = float(numbers[0] in intervals)
            y_conflict = 1. - y_match
    frame = np.array(comparison, dtype=float).reshape(-1,5)
    result = np.zeros(len(FEATURE_NAMES))
    if len(frame):
        global_exact, exact, conflict, strength, typed = frame.T
        t = frame[typed.astype(bool)]
        result[:13] = [len(frame),global_exact.mean(),exact.mean(),conflict.mean(),
                       (1-strength).mean(),exact.max(),conflict.max(),exact.min(),
                       strength.mean(),min(event_cover,default=0.),typed.sum(),
                       t[:,1].mean() if len(t) else 0.,t[:,2].mean() if len(t) else 0.]
    if schedules:
        result[13:15] = max(schedules), 1.-max(schedules)
    result[15:17] = y_match, y_conflict
    if bounds:
        matching = max((w for w,b in bounds if b),default=0.)
        mismatching = max((w for w,b in bounds if not b),default=0.)
        result[17:] = matching,max(0.,mismatching-matching)
    return result


def feature_matrix(frame):
    frame = frame.reset_index(drop=True)
    output = np.zeros((len(frame),len(FEATURE_NAMES)))
    for text, rows in frame.groupby('text', sort=False):
        segments = [s.strip() for s in EVENT_BOUNDARY.split(sol.preprocess_emojis_and_symbols(text)) if s.strip()]
        evidence = [event(segment) for segment in segments]
        if not evidence:
            evidence = [event(text)]
        counts = Counter(w for e in evidence for w in e[0])
        idf = {w: 1. + np.log((1.+len(evidence))/(1.+n)) for w,n in counts.items()}
        for i, claim in zip(rows.index, rows.claim):
            output[i] = numeric_evidence(claim, evidence, idf)
    return output


def pairs_array(groups):
    return np.array([(u,v) for u,v,*_ in sol.get_candidate_sc_pairs(groups)],dtype=int).reshape(-1,2)


def explicit_direction(features, pairs):
    # Compare the same calendar occurrence or the same narrated year interval.
    signed = features[:,[13,15]]-features[:,[14,16]]
    u,v = pairs.T
    a,b = signed[u],signed[v]
    votes = np.where(a*b < 0,a,0.)
    return np.sign(votes.sum(1))


def fit_signal(features, labels, pairs):
    valid = features[:,0] > 0
    row = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=300, random_state=42))
    row.fit(features[valid], labels[valid])
    np.testing.assert_array_equal(row.classes_,[0,1,2])
    prior = np.bincount(labels[valid], minlength=3)/valid.sum()
    u,v = pairs.T
    sc = ((labels[u]==0)&(labels[v]==2)) | ((labels[u]==2)&(labels[v]==0))
    differences = features[u[sc]] - features[v[sc]]
    target = labels[u[sc]]==2
    pair = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(
        C=.3, fit_intercept=False, max_iter=300, random_state=42))
    pair.fit(np.concatenate((differences,-differences)), np.concatenate((target,~target)))
    direct = explicit_direction(features,pairs)[sc]
    choices = direct!=0.
    correct = ((direct[choices]>0)==target[choices]).sum()
    precision = (correct+2.)/(choices.sum()+4.)
    direct_odds = max(0.,np.log(precision/(1.-precision)))
    return row, np.log(prior), pair, direct_odds


def apply_signal(models, features, pairs):
    row, log_prior, pair, direct_odds = models
    logits = row.decision_function(features)
    residual = logits - log_prior
    residual[features[:,0] == 0] = 0.
    u,v = pairs.T
    score = pair.decision_function(features[u]-features[v])
    return logits, residual, score, direct_odds*explicit_direction(features,pairs)


def subset_groups(groups, mask):
    index = np.full(len(mask),-1,dtype=int)
    index[mask] = np.arange(mask.sum())
    output = []
    for rows, clusters, similarities in groups:
        if not np.all(mask[rows]==mask[rows[0]]):
            raise ValueError('A split crosses a post boundary')
        if mask[rows[0]]:
            output.append((index[rows].tolist(),clusters,similarities))
    return output


def independent_validation(features, labels, groups, folds):
    pairs = pairs_array(groups)
    u,v = pairs.T
    if not np.array_equal(folds[u],folds[v]):
        raise ValueError('A split crosses a candidate pair')
    oof = np.empty((len(labels),3))
    value = np.empty(len(pairs))
    exact = np.empty(len(pairs))
    for fold in range(5):
        held = folds==fold
        model = fit_signal(features[~held], labels[~held], pairs_array(subset_groups(groups,~held)))
        take = folds[u]==fold
        pos = np.full(len(labels),-1,dtype=int)
        pos[held] = np.arange(held.sum())
        oof[held], _, value[take], exact[take] = apply_signal(model,features[held],pos[pairs[take]])
    true_sc = ((labels[u]==0)&(labels[v]==2)) | ((labels[u]==2)&(labels[v]==0))
    has_nums = (features[u,0] + features[v,0])>0
    stats = {'all_rows': family.metrics(labels,oof.argmax(1),np.ones(len(labels),bool)),
             'numeric_rows': family.metrics(labels,oof.argmax(1),features[:,0]>0),
             'pair_accuracy': {}}
    for name, mask in [('all',true_sc),('numeric',true_sc&has_nums),('nonzero',true_sc&(value!=0))]:
        n = int(mask.sum())
        score = np.where(value[mask] == 0,.5,(value[mask]>0)==(labels[u[mask]]==2)).mean()
        stats['pair_accuracy'][name] = {'n': n, 'accuracy': float(score)}
    verified = true_sc&(exact!=0)
    stats['exact_pair_accuracy'] = {'n': int(verified.sum()), 'accuracy':
        float(((exact[verified]>0)==(labels[u[verified]]==2)).mean()) if verified.any() else None}
    return oof, pairs, value, exact, stats


def augment(posts, pairs, row, pair, exact):
    pair_by_row = {int(u): (int(v),np.asarray([d,e])) for (u,v),d,e in zip(pairs,pair,exact)}
    output = []
    for rows,scores,offset in posts:
        choices = family.assignments(len(rows))
        row_scores = row[rows][np.arange(len(rows)),choices].sum(1)
        evidence = np.zeros((len(choices),2))
        positions = {r:i for i,r in enumerate(rows)}
        for u in rows:
            if u not in pair_by_row:
                continue
            v,d = pair_by_row[u]
            ii,jj = positions[u],positions[v]
            evidence[(choices[:,ii]==2)&(choices[:,jj]==0)] += np.log(2*expit(np.clip(d,-12.,12.)))
            evidence[(choices[:,ii]==0)&(choices[:,jj]==2)] += np.log(2*expit(np.clip(-d,-12.,12.)))
        output.append((rows,np.column_stack((scores,row_scores,evidence)),offset))
    return output


def fit_decoder(posts, labels, recipe):
    columns = [0,1,2]
    if recipe in ('row','row_pair'):
        columns.append(3)
    if recipe in ('pair','row_pair'):
        columns.append(4)
    if recipe == 'exact_pair':
        columns.append(5)
    center = np.array([.5,.7,.7,0.,0.,0.])[columns]
    selected = [(s[:,columns],o,np.ravel_multi_index(tuple(labels[r]),(3,)*len(r))) for r,s,o in posts]

    def objective(w):
        loss = 0.
        grad = np.zeros_like(w)
        for s,o,t in selected:
            score = s@w+o
            loss += logsumexp(score)-score[t]
            grad += softmax(score)@s-s[t]
        delta = w-center
        return loss/len(selected)+.025*delta@delta, grad/len(selected)+.05*delta

    result = minimize(objective, center, jac=True, bounds=[(.05,4.)]*3+[(0.,4.)]*(len(center)-3),method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.zeros(6)
    weights[columns] = result.x
    return weights


def inner_report(posts, val, labels, is_calibration, recipe):
    part = {r[0]: int.from_bytes(hashlib.sha256(('verifier-inner-v1:'+val.text.iloc[r[0]]).encode()).digest()[:4],'big')%4
            for r,_,_ in posts}
    prediction = np.zeros(len(val),dtype=int)
    losses = []
    for k in range(4):
        w = fit_decoder([p for p in posts if part[p[0][0]]!=k],labels,recipe)
        for rows,scores,offset in posts:
            if part[rows[0]] != k:
                continue
            logits = scores@w+offset
            target = np.ravel_multi_index(tuple(labels[rows]),(3,)*len(rows))
            losses.append(logsumexp(logits)-logits[target])
            prediction[rows] = family.assignments(len(rows))[logits.argmax()]
    return {**family.metrics(labels,prediction,is_calibration),'joint_nll':float(np.mean(losses))}


def solve(args):
    started = time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    train,test,tr,te = run.read_data(args.data_dir)
    signatures = {'train_sha':run.sha_file(tr),'test_sha':run.sha_file(te)}
    qmeta = json.loads((args.qwen_dir/'metrics.json').read_text(encoding='utf-8'))
    if any(qmeta.get(k)!=v for k,v in signatures.items()):
        raise ValueError('Qwen probability archive does not match the input data')
    labels = train.label.map(CLASS_MAP).to_numpy()
    numeric = feature_matrix(train)
    x, groups = family.features(train)
    test_numeric = feature_matrix(test)
    tx,test_groups = family.features(test)
    print('Extracted numeric and baseline structural features',flush=True)
    if args.folds:
        manifest = json.loads(args.folds.with_name('folds_manifest.json').read_text(encoding='utf-8'))
        if manifest['input_sha256'] != signatures['train_sha'] or manifest['folds_sha256'] != run.sha_file(args.folds):
            raise ValueError('Unexpected fold dataset signature')
        folds = np.load(args.folds,allow_pickle=False)
        if folds.shape!=(len(train),) or sorted(set(folds))!=list(range(5)):
            raise ValueError('Expected five grouped folds')
        oof,pair_rows,pair_oof,pair_exact,independent = independent_validation(numeric,labels,groups,folds)
        run.atomic_npz(args.output/'independent_oof.npz',ids=train.id.to_numpy(dtype=str),logits=oof,
                       pair_ids=train.id.to_numpy(dtype=str)[pair_rows],pair_logits=pair_oof,
                       exact_pair_logits=pair_exact,folds=folds)
    else:
        independent = None
    is_fit = run.group_folds(train,2027)!=0
    val = train.loc[~is_fit].reset_index(drop=True)
    fit_groups = subset_groups(groups,is_fit)
    val_groups = subset_groups(groups,~is_fit)
    tree = CatBoostClassifier(iterations=650,depth=4,learning_rate=.04,l2_leaf_reg=10,
        random_seed=2027,thread_count=4,verbose=False,allow_writing_files=False)
    tree.fit(x[is_fit],labels[is_fit])
    prior = family.learn_family_prior(fit_groups,x[is_fit],labels[is_fit])
    val_p = family.load_probabilities(args.qwen_dir/'validation_epoch_2.npz',val.id)
    test_p = family.load_probabilities(args.qwen_dir/'test_predictions.npz',test.id)
    model = fit_signal(numeric[is_fit],labels[is_fit],pairs_array(fit_groups))
    augmented = []
    predictions = []
    for f,dense,extra,gr,p in ((val,x[~is_fit],numeric[~is_fit],val_groups,val_p),
                              (test,tx,test_numeric,test_groups,test_p)):
        pairs = pairs_array(gr)
        logits,residual,orientation,exact = apply_signal(model,extra,pairs)
        baseline = family.prepare_posts(gr,dense,p,tree.predict_proba(dense),prior)
        augmented.append(augment(baseline,pairs,residual,orientation,exact))
        predictions.append((f.id.to_numpy(dtype=str),extra,logits,residual,pairs,orientation,exact))
    truth = labels[~is_fit]
    calibration = val.text.map(family.is_calibration).to_numpy()
    cal_posts = [p for p in augmented[0] if calibration[p[0][0]]]
    inner = {recipe:inner_report(cal_posts,val,truth,calibration,recipe) for recipe in RECIPES}
    allowed = [r for r in RECIPES if inner[r]['macro_f1']>=inner['baseline']['macro_f1']-1e-12]
    chosen = args.recipe or min(allowed,key=lambda r: inner[r]['joint_nll'])
    base_w = fit_decoder(cal_posts,truth,'baseline')
    base_val = family.predict_posts(augmented[0],base_w,len(val))
    base_test = family.predict_posts(augmented[1],base_w,len(test))
    if args.baseline:
        with np.load(args.baseline,allow_pickle=False) as z:
            for k,expected in [('ids',val.id.to_numpy(dtype=str)),('true',truth),('calibration',calibration),('family_model',base_val)]:
                np.testing.assert_array_equal(z[k],expected)
    w = fit_decoder(cal_posts,truth,chosen)
    pred = family.predict_posts(augmented[0],w,len(val))
    ans = family.predict_posts(augmented[1],w,len(test))
    evaluation = ~calibration
    corrected = int(((base_val!=truth)&(pred==truth)&evaluation).sum())
    introduced = int(((base_val==truth)&(pred!=truth)&evaluation).sum())
    report = {'seed':42,'signatures':signatures,'independent_5fold':independent,
              'inner_calibration':inner,'chosen':chosen,'weights':w.tolist(),
              'baseline_evaluation':family.metrics(truth,base_val,evaluation),
              'candidate_evaluation':family.metrics(truth,pred,evaluation),
              'evaluation_corrected':corrected,'evaluation_introduced':introduced,
              'evaluation_interval':family.paired_interval([r for r,_,_ in augmented[0] if evaluation[r[0]]],truth,pred,base_val),
              'test_changes':int((base_test!=ans).sum()),'time_seconds':time.monotonic()-started}
    report['variants'] = {}
    for recipe in RECIPES:
        coef = fit_decoder(cal_posts,truth,recipe)
        alt = family.predict_posts(augmented[0],coef,len(val))
        alt_test = family.predict_posts(augmented[1],coef,len(test))
        report['variants'][recipe] = {'weights':coef.tolist(),'evaluation':family.metrics(truth,alt,evaluation),
                                      'test_changes':int((base_test!=alt_test).sum())}
    submission = pd.DataFrame({'id': test.id,'label':np.asarray(run.LABELS)[ans]})
    run.validate_submission(submission,test)
    submission.to_csv(args.output/'submission_verifier.csv',index=False)
    report['csv_sha256'] = run.sha_file(args.output/'submission_verifier.csv')
    for split,data in zip(('validation','test'),predictions):
        ids,extra,logits,residual,pairs,orientation,exact = data
        run.atomic_npz(args.output/(split+'_evidence.npz'),ids=ids,features=extra,logits=logits,
                       residual=residual,pair_ids=ids[pairs],pair_logits=orientation,
                       exact_pair_logits=exact,names=np.asarray(FEATURE_NAMES))
    run.atomic_json(args.output/'comparison.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--qwen-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--folds',type=Path)
    parser.add_argument('--recipe',choices=RECIPES)
    with threadpool_limits(limits=2):
        solve(parser.parse_args())
