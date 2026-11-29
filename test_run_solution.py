"""Checks for evidence preservation, label isolation and submission validity."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import solution as sol
import run_solution as run


class BudgetTokenizer:
    def __call__(self, premises, hypotheses, **kwargs):
        return {'input_ids':[[1]* (len(p)+len(h)+4) for p,h in zip(premises,hypotheses)]}


class PipelineTests(unittest.TestCase):
    def test_context_is_dropped_before_evidence(self):
        enc, stats = run.encode_inputs(BudgetTokenizer(),(['полный текст'],['цель'],['x'*100]),30)
        self.assertEqual(len(enc['input_ids'][0]),len('полный текстцель')+4)
        self.assertEqual(stats['optional_context_removed'],1)
        self.assertEqual(stats['evidence_truncated'],0)

    def test_overlong_evidence_fails_explicitly(self):
        with self.assertRaises(ValueError):
            run.encode_inputs(BudgetTokenizer(),(['a'*100],['b'],['']),30)

    def test_labels_cannot_change_inputs(self):
        df = pd.DataFrame({'id':['a','b'],
            'text':['⟦e:abc123⟧ выступит 12 октября.']*2,
            'claim':['⟦e:abc123⟧ выступит 12 октября.','⟦e:abc123⟧ выступит 15 октября.'],
            'label':['supported','contradicted']})
        _,_,groups,*_ = sol.extract_all_features(df)
        first = run.compact_inputs(df,groups)
        df['label'] = ['not_stated']*2
        self.assertEqual(first,run.compact_inputs(df,groups))
        self.assertTrue(all('ENTITY1' in p for p in first[0]))
        self.assertTrue(all('ENTITY1' in p for p in first[1]))

    def test_posts_never_cross_folds(self):
        df = pd.DataFrame({'text':np.repeat([f'post{i}' for i in range(20)],3)})
        folds = run.group_folds(df)
        self.assertTrue((df.assign(fold=folds).groupby('text').fold.nunique()==1).all())
        np.testing.assert_array_equal(folds,run.group_folds(df))

    def test_ids_cache_loads_without_pickle(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'fold.npz'
            run.atomic_npz(path,ids=np.array(['a','b'],dtype=str),probs=np.ones((2,3))/3)
            with np.load(path,allow_pickle=False) as ck:
                np.testing.assert_array_equal(ck['ids'],['a','b'])

    def test_invalid_submission_rejected(self):
        test = pd.DataFrame({'id':['a','b']})
        good = pd.DataFrame({'id':['a','b'],'label':['supported','contradicted']})
        run.validate_submission(good,test)
        for bad in [good.iloc[::-1].reset_index(drop=True),good.assign(id=['a','a']),
                    good.assign(label=['supported','unknown']),good.assign(extra=0)]:
            with self.assertRaises(ValueError):
                run.validate_submission(bad,test)


if __name__=='__main__':
    unittest.main()
