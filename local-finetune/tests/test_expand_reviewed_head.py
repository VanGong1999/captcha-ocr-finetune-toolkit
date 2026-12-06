import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,'PyTorch required')
class ExpandHeadTests(unittest.TestCase):
    def test_retains_trained_rows_and_initializes_only_new_train_character_from_official(self):
        from expand_reviewed_head import extend_linear
        trained=torch.nn.Linear(2,3);official=torch.nn.Linear(2,5)
        before=trained.weight.detach().clone()
        head,chars=extend_linear(trained,['blank','甲','A'],official,['blank','抉','A','乙','甲'],['甲抉A'])
        self.assertEqual(chars,['blank','甲','A','抉'])
        self.assertTrue(torch.equal(head.weight[:3],trained.weight))
        self.assertTrue(torch.equal(head.bias[:3],trained.bias))
        self.assertTrue(torch.equal(head.weight[3],official.weight[1]))
        self.assertTrue(torch.equal(head.bias[3],official.bias[1]))
        self.assertTrue(torch.equal(trained.weight,before))
        self.assertNotIn('乙',chars)

    def test_missing_public_character_and_incompatible_features_are_rejected(self):
        from expand_reviewed_head import extend_linear
        with self.assertRaises(ValueError):extend_linear(torch.nn.Linear(2,2),['blank','A'],torch.nn.Linear(2,2),['blank','A'],['抉'])
        with self.assertRaises(ValueError):extend_linear(torch.nn.Linear(2,2),['blank','A'],torch.nn.Linear(3,3),['blank','A','抉'],['抉'])
