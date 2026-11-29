"""Frozen replay must preserve rows and skip components whose weight is zero."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
import pandas as pd
import run_solution as run
import finalize_solution as final


class FrozenRecipeTests(unittest.TestCase):
    def fixture(self,parent):
        data,parent_run = parent/'data',parent/'run'
        data.mkdir(); parent_run.mkdir()
        train = pd.DataFrame({'id':['a','b','c'],'text':['Первый пост.','Второй пост.','Третий пост.'],
            'claim':['Первое утверждение.','Второе утверждение.','Третье утверждение.'],
            'label':run.LABELS})
        test = pd.DataFrame({'id':['x'],'text':['Новый пост.'],'claim':['Новое утверждение.']})
        train.to_csv(data/'train.csv',index=False); test.to_csv(data/'test.csv',index=False)
        manifest = {'train_sha':run.sha_file(data/'train.csv'),'model_files':{'model.safetensors':'model-sha'},
                    'sources':{},'epochs':4}
        run.atomic_json(parent_run/'manifest.json',manifest)
        probs = np.array([[.98,.01,.01],[.01,.98,.01],[.01,.01,.98]],dtype=np.float32)
        run.atomic_npz(parent_run/'predictions.npz',neural_oof=probs,structural_oof=probs,
            neural_test=probs[2:3],structural_test=probs[2:3],folds=np.array([0,1,2]),
            train_ids=train.id.to_numpy(dtype=str),test_ids=test.id.to_numpy(dtype=str))
        recipe = {'train_sha':manifest['train_sha'],'model_sha':'model-sha','sources':{},
            'finalizer_sha':run.sha_file(Path('finalize_solution.py')),'training':{'epochs':4},
            'parameters':{'kind':'base','cpu_weight':0.,'penalty':0.,'post_cap':0.,'pair_weight':0.}}
        return data,parent_run,recipe

    def test_unused_models_are_not_fitted(self):
        with tempfile.TemporaryDirectory(prefix='nto_recipe_') as folder:
            parent = Path(folder).resolve()
            self.assertTrue(parent.is_relative_to(Path(tempfile.gettempdir()).resolve()))
            data,root,recipe = self.fixture(parent)
            with (redirect_stdout(StringIO()),
                  patch.object(final,'compute',side_effect=AssertionError('Unused lexical model')),
                  patch.object(final,'train_pairs',side_effect=AssertionError('Unused pair model'))):
                report = final.replay(root,data,recipe)
            submission = pd.read_csv(root/'submission_final.csv')
            self.assertEqual(submission.to_dict('list'),{'id':['x'],'label':['supported']})
            self.assertEqual(report['mode'],'frozen_recipe')
            self.assertEqual(report['oof_f1'],1.)

    def test_wrong_training_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='nto_recipe_') as folder:
            parent = Path(folder).resolve()
            self.assertTrue(parent.is_relative_to(Path(tempfile.gettempdir()).resolve()))
            data,root,recipe = self.fixture(parent)
            recipe['training']['epochs'] = 3
            with self.assertRaises(ValueError):
                final.replay(root,data,recipe)


if __name__=='__main__':
    unittest.main()
