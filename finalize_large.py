"""Select a small fixed ensemble of independently cross-validated components."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,classification_report
import run_large as run
import solution as sol
from train_sparse_large import compute
from train_pair_rank_large import train as train_pairs


def soften(p,temperature):
    p = np.clip(p.astype(np.float64),1e-9,1.)**(1./temperature)
    return p/p.sum(1,keepdims=True)


def decode_pair(probabilities,groups,features,penalty,pairs,weight,post_cap=0.):
    if weight==0 and post_cap==0:
        return run.decode(probabilities,groups,features,penalty)
    return run.helpers.decode_post_groups_gm(probabilities,pairs,groups,features,
        fam2_minpair_dup_pen=penalty,fam2_other_sc_dup_pen=penalty,fam2_other_nn_dup_pen=0.,
        fam2_nonmin_sc_pen=0.,fam3_dup_pen=penalty,hub_n_pen=0.,third_s_pen=0.,
        post_cap2_pen=post_cap,pair_weight=weight,post5_min1_pen=0.)


def store(root,train,test,y,folds,best,rows,mode):
    submission = pd.DataFrame({'id':test.id,'label':np.array(run.LABELS)[best[3]]})
    run.validate_submission(submission,test)
    temporary = root/'submission_final.tmp.csv'
    submission.to_csv(temporary,index=False)
    temporary.replace(root/'submission_final.csv')
    train.assign(prediction=np.array(run.LABELS)[best[2]],fold=folds).loc[y!=best[2]].to_csv(root/'final_errors.csv',index=False)
    report = {'complete':True,'mode':mode,'oof_f1':best[0],'selected':best[1],
        'recipes':[{'f1':score,'config':config} for score,config,_,_ in rows],
        'fold_f1':[float(f1_score(y[folds==f],best[2][folds==f],average='macro')) for f in range(3)],
        'classification':classification_report(y,best[2],target_names=run.LABELS,output_dict=True),
        'validation':'Post-grouped OOF, no legacy checkpoints or pseudo-labels. '
                     'Initial selection used nine base recipes, seven mixtures, two post-cap penalties '
                     'and five pair-verifier weights; selecting on OOF introduces optimism. '
                     'A frozen replay uses those selected parameters without repeating selection.',
        'source_sha256':run.sha_file(Path(__file__)),'submission_rows':len(submission)}
    run.atomic_json(root/'final_report.json',report)
    print(f'FINAL: {root/"submission_final.csv"}; OOF F1={best[0]:.6f}',flush=True)
    return report


def replay(root,data_dir,recipe,deadline=None):
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    assert recipe['train_sha']==manifest['train_sha']
    assert recipe['model_sha']==manifest['model_files']['model.safetensors']
    assert recipe['sources']==manifest['sources']
    assert recipe['finalizer_sha']==run.sha_file(Path(__file__))
    for key,value in recipe['training'].items():
        if manifest[key]!=value:
            raise ValueError(f'Frozen recipe requires {key}={value}; use --validate-ensemble for a new experiment')
    config = recipe['parameters']
    if config['kind'] not in ['base','blend'] or not 0<=config['cpu_weight']<=1:
        raise ValueError('Invalid frozen recipe')
    train,test,_,_ = run.read_data(data_dir)
    y = train.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    with np.load(root/'predictions.npz',allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck['train_ids'],train.id)
        np.testing.assert_array_equal(ck['test_ids'],test.id)
        nn,nt,cat,ct,folds = [ck[k] for k in ['neural_oof','neural_test','structural_oof','structural_test','folds']]
    weight = config['cpu_weight']
    if config['kind']=='base':
        p,q = (1-weight)*nn+weight*cat,(1-weight)*nt+weight*ct
    else:
        assert recipe['sparse_sha']==run.sha_file(Path('train_sparse_large.py'))
        lexical,lexical_test = compute(root,data_dir)
        p = (1-weight)*soften(nn,config['temperature'])+weight*(.5*cat+.5*lexical)
        q = (1-weight)*soften(nt,config['temperature'])+weight*(.5*ct+.5*lexical_test)
    if config['pair_weight']:
        assert recipe['rank_sha']==run.sha_file(Path('train_pair_rank_large.py'))
        pair_oof,pair_test = train_pairs(root,data_dir,deadline)
    else:
        pair_oof,pair_test = {},{}
    xt,_,gt,*_ = sol.extract_all_features(train)
    xe,_,ge,*_ = sol.extract_all_features(test)
    pred = decode_pair(p,gt,xt,config['penalty'],pair_oof,config['pair_weight'],config['post_cap'])
    test_pred = decode_pair(q,ge,xe,config['penalty'],pair_test,config['pair_weight'],config['post_cap'])
    best = (float(f1_score(y,pred,average='macro')),config,pred,test_pred)
    return store(root,train,test,y,folds,best,[best],'frozen_recipe')


def finalize(root,data_dir=Path('.'),deadline=None,use_recipe=True):
    recipe_path = Path(__file__).with_name('recipe_large.json')
    if use_recipe and recipe_path.exists():
        return replay(root,data_dir,json.loads(recipe_path.read_text(encoding='utf-8')),deadline)
    train,test,_,_ = run.read_data(data_dir)
    y = train.label.map(dict(zip(run.LABELS,range(3)))).to_numpy()
    base = json.loads((root/'report.json').read_text(encoding='utf-8'))
    if not base['complete']:
        raise RuntimeError('Incomplete neural run')
    lexical,lexical_test = compute(root,data_dir)
    with np.load(root/'predictions.npz',allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck['train_ids'],train.id)
        np.testing.assert_array_equal(ck['test_ids'],test.id)
        nn,nt,cat,ct,folds = [ck[k] for k in ['neural_oof','neural_test','structural_oof','structural_test','folds']]
    xt,_,gt,*_ = sol.extract_all_features(train)
    xe,_,ge,*_ = sol.extract_all_features(test)
    w,k = base['selected']['structural_weight'],base['selected']['penalty']
    p,q = (1-w)*nn+w*cat,(1-w)*nt+w*ct
    rows = []
    def add(config,p,q,penalty):
        a,b = run.decode(p,gt,xt,penalty),run.decode(q,ge,xe,penalty)
        score = float(f1_score(y,a,average='macro'))
        rows.append((score,config,a,b))
        print('final recipe',config,score,flush=True)
    add({'kind':'base','cpu_weight':w,'penalty':k},p,q,k)
    cpu,cpu_test = .5*cat+.5*lexical,.5*ct+.5*lexical_test
    for temperature in [1.,2.]:
        for weight in [.15,.30,.45]:
            p = (1-weight)*soften(nn,temperature)+weight*cpu
            q = (1-weight)*soften(nt,temperature)+weight*cpu_test
            add({'kind':'blend','temperature':temperature,'cpu_weight':weight,'penalty':k},p,q,k)
    best = max(rows,key=lambda r:r[0])
    pair_oof,pair_test = train_pairs(root,data_dir,deadline)
    selected_config = dict(best[1])
    selected_config.update(pair_weight=0.,post_cap=0.)
    best = (best[0],selected_config,best[2],best[3])
    rows = [(score,dict(config,pair_weight=0.,post_cap=0.),a,b) for score,config,a,b in rows]
    config = best[1]
    weight = config['cpu_weight']
    if config['kind']=='base':
        p,q = (1-weight)*nn+weight*cat,(1-weight)*nt+weight*ct
    else:
        p = (1-weight)*soften(nn,config['temperature'])+weight*cpu
        q = (1-weight)*soften(nt,config['temperature'])+weight*cpu_test
    for cap in [4.,8.]:
        a = decode_pair(p,gt,xt,k,{},0.,cap)
        b = decode_pair(q,ge,xe,k,{},0.,cap)
        score = float(f1_score(y,a,average='macro'))
        rows.append((score,dict(config,post_cap=cap),a,b))
        print('final post cap penalty',cap,score,flush=True)
    config = max(rows,key=lambda r:r[0])[1]
    for pair_weight in [.25,.5,1.,2.,4.]:
        a = decode_pair(p,gt,xt,k,pair_oof,pair_weight,config['post_cap'])
        b = decode_pair(q,ge,xe,k,pair_test,pair_weight,config['post_cap'])
        score = float(f1_score(y,a,average='macro'))
        candidate = dict(config,pair_weight=pair_weight)
        rows.append((score,candidate,a,b))
        print('final pair weight',pair_weight,score,flush=True)
    best = max(rows,key=lambda r:r[0])
    return store(root,train,test,y,folds,best,rows,'validation_search')
