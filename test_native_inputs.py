import unittest
import pandas as pd
import solution as sol
import run_native as native


class NativeInputsTests(unittest.TestCase):
    def test_another_claim_cannot_change_the_target_pair(self):
        df = pd.DataFrame({'text':['⟦e:zzz⟧ выступит 12 октября.']*2,
            'claim':['⟦e:zzz⟧ выступит 12 октября.','⟦e:aaa⟧ выступит 12 октября.']})
        _,_,groups,*_ = sol.extract_all_features(df)
        first = native.compact_inputs(df,groups)
        df.loc[1,'claim'] = 'У ⟦e:bbb⟧ изменился график выступлений.'
        _,_,groups,*_ = sol.extract_all_features(df)
        second = native.compact_inputs(df,groups)
        self.assertEqual(first[0][0],second[0][0])
        self.assertEqual(first[1][0],second[1][0])
        self.assertEqual(first[2],['',''])
        self.assertIn('ENTITY1',first[0][0])
        self.assertIn('ENTITY2',first[1][1])


if __name__=='__main__':
    unittest.main()
