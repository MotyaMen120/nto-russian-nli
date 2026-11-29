import unittest
import pandas as pd
import numpy as np
import torch
from types import SimpleNamespace
from train_pair_rank import native_pair_inputs as pair_inputs
from finalize_solution import decode_pair
import run_solution as run


class PairInputTests(unittest.TestCase):
    def test_nli_head_alignment_is_correct_and_idempotent(self):
        model = torch.nn.Module()
        model.classifier = torch.nn.Linear(2,3)
        model.config = SimpleNamespace(id2label={0:'entailment',1:'neutral',2:'contradiction'})
        with torch.no_grad():
            model.classifier.weight.copy_(torch.tensor([[0.,0.],[1.,1.],[2.,2.]]))
            model.classifier.bias.copy_(torch.tensor([0.,1.,2.]))
        run.helpers.align_pretrained_nli_head(model)
        torch.testing.assert_close(model.classifier.bias,torch.tensor([2.,1.,0.]))
        run.helpers.align_pretrained_nli_head(model)
        torch.testing.assert_close(model.classifier.bias,torch.tensor([2.,1.,0.]))

    def test_pair_probability_direction(self):
        probabilities = np.array([[.45,.05,.50],[.50,.05,.45]])
        groups = [([0,1],[[0,1]],np.array([[1.,.9],[.9,1.]]))]
        features = np.zeros((2,93)); features[:,57] = 1
        first = decode_pair(probabilities,groups,features,2.5,{(0,1):.01,(1,0):.99},1.)
        np.testing.assert_array_equal(first,[0,2])
        swapped = decode_pair(probabilities[::-1],groups,features,2.5,{(0,1):.99,(1,0):.01},1.)
        np.testing.assert_array_equal(first,swapped[::-1])

    def test_soft_post_cap(self):
        probabilities = np.array([[.01,.01,.98],[.02,.02,.96],[.25,.05,.70]])
        groups = [([0,1,2],[[0],[1],[2]],np.eye(3))]
        features = np.zeros((3,93))
        unconstrained = decode_pair(probabilities,groups,features,0.,{},0.)
        constrained = decode_pair(probabilities,groups,features,0.,{},0.,8.)
        self.assertEqual(int((unconstrained==2).sum()),3)
        self.assertEqual(int((constrained==2).sum()),2)
        self.assertEqual(int(constrained[2]),0)

    def test_reverse_order_and_label_isolation(self):
        df = pd.DataFrame({'text':['⟦e:abc⟧ выступит 12 октября.']*2,
            'claim':['⟦e:abc⟧ выступит 12 октября.','⟦e:abc⟧ выступит 15 октября.'],
            'label':['supported','contradicted']})
        inputs = pair_inputs(df,[(0,1,.8,2)])
        df['label'] = ['not_stated']*2
        self.assertEqual(inputs,pair_inputs(df,[(0,1,.8,2)]))
        premises,targets,_ = inputs
        self.assertEqual(premises[0],premises[1])
        self.assertNotIn('⟦e:',premises[0])
        self.assertIn('ENTITY1',premises[0])
        self.assertIn('12',targets[0]); self.assertNotIn('15',targets[0])
        self.assertIn('15',targets[1]); self.assertNotIn('12',targets[1])


if __name__=='__main__':
    unittest.main()
