import sys
import unittest
from pathlib import Path
import copy
import numpy as np
import torch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class TinyConvOCR(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv2d(3,4,3,padding=1);self.pool=torch.nn.AdaptiveAvgPool2d((1,40));self.head=torch.nn.Linear(4,3)
    def forward(self,x):
        x=self.pool(self.conv(x)).squeeze(2).transpose(1,2)
        return SimpleNamespace(last_hidden_state=self.head(x).softmax(-1))

class NativeLayoutTests(unittest.TestCase):
    def test_memory_stop_uses_both_live_and_driver_allocation_at_sixty_percent(self):
        from native_layout_probe import memory_limit_reached
        self.assertFalse(memory_limit_reached({'allocated_bytes':59,'driver_bytes':59,'recommended_bytes':100}))
        self.assertTrue(memory_limit_reached({'allocated_bytes':61,'driver_bytes':30,'recommended_bytes':100}))
        self.assertTrue(memory_limit_reached({'allocated_bytes':30,'driver_bytes':61,'recommended_bytes':100}))
        self.assertFalse(memory_limit_reached({'allocated_bytes':None,'driver_bytes':None,'recommended_bytes':None}))

    def test_order_alternates_and_reverse_swaps_the_first_variant(self):
        from native_layout_probe import pair_order
        self.assertEqual(pair_order(0),['nchw','channels_last'])
        self.assertEqual(pair_order(1),['channels_last','nchw'])
        self.assertEqual(pair_order(0,reverse=True),['channels_last','nchw'])

    def test_pipeline_includes_host_layout_and_matches_full_probabilities(self):
        from native_layout_probe import pipeline,compare_outputs
        torch.set_num_threads(1)
        native=TinyConvOCR().eval();candidate=copy.deepcopy(native).to(memory_format=torch.channels_last)
        images=[np.full((24,100,3),65,dtype=np.uint8),np.full((32,200,3),180,dtype=np.uint8)]
        chars=['','a','B']
        a=pipeline(native,chars,images,'cpu','nchw');b=pipeline(candidate,chars,images,'cpu','channels_last')
        self.assertEqual(a['input_layout'],'nchw');self.assertEqual(b['input_layout'],'channels_last')
        self.assertTrue(b['input_is_channels_last'])
        parity=compare_outputs(a,b,[True,False])
        self.assertTrue(parity['parity']);self.assertEqual(parity['index_mismatches'],0)
        self.assertFalse(any(parameter.grad is not None for parameter in candidate.parameters()))

    def test_candidate_requires_same_batch_speed_real_parity_and_reverse_confirmation(self):
        from native_layout_probe import integration_decision
        good={'speedup':1.1,'parity':True,'repeats':9}
        self.assertFalse(integration_decision(good,None,True)['recommend_optional_integration'])
        self.assertFalse(integration_decision(good,good,False)['recommend_optional_integration'])
        bad={'speedup':1.02,'parity':True,'repeats':9}
        self.assertFalse(integration_decision(good,bad,True)['recommend_optional_integration'])
        self.assertTrue(integration_decision(good,good,True)['recommend_optional_integration'])

if __name__=='__main__':unittest.main()
