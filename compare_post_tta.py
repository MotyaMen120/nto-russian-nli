from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import qwen_family as family
import run_solution as run
from sklearn.metrics import f1_score

def main():
    parser = argparse.ArgumentParser(description='Compare CSVs and matched validation predictions')
    parser.add_argument('--candidate', type=Path, default=Path('push99/post_candidate'))
    args = parser.parse_args()
    old=Path('gemini_review/verified')
    new=args.candidate
    train,test,_,_=run.read_data(Path('.'))
    val=train.loc[run.group_folds(train,2027)==0].reset_index(drop=True)
    with np.load(old/'validation.npz') as before,np.load(new/'validation.npz') as after:
        for field in ('ids','true','calibration'):
            np.testing.assert_array_equal(before[field],after[field])
        np.testing.assert_array_equal(val.id,after['ids'])
        y=after['true']; a=before['family_model']; b=after['family_model']; c=after['calibration']
    report={}
    for split,mask in [('calibration',c),('evaluation',~c)]:
        report[split]={'base':f1_score(y[mask],a[mask],average='macro'),'candidate':f1_score(y[mask],b[mask],average='macro'),
          'fixed':int(((a!=y)&(b==y)&mask).sum()),'introduced':int(((a==y)&(b!=y)&mask).sum()),
          'candidate_errors':int(((b!=y)&mask).sum())}
    groups=[g.index.to_numpy() for _,g in val.loc[~c].groupby('text',sort=False)]
    report['delta_interval']=family.paired_interval(groups,y,b,a)
    a,b=[pd.read_csv(path/'submission_qwen_family.csv') for path in (old,new)]
    for x in (a,b):
        run.validate_submission(x,test);np.testing.assert_array_equal(x.id,test.id)
    report['test_changes']=int((b.label!=a.label).sum())
    run.atomic_json(new/'comparison.json',report)
    print(json.dumps(report))
if __name__=='__main__':
    main()
