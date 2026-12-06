import sys
import os
import unittest
import torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class ExperimentTests(unittest.TestCase):
    def test_decision_rejects_micro_only_improvement(self):
        from experiment import adoption_decision
        self.assertFalse(adoption_decision([10,10,10],[12,12,12],True)['adopt'])

    def test_decision_requires_numeric_parity(self):
        from experiment import adoption_decision
        self.assertFalse(adoption_decision([10,10,10],[5,5,5],False)['adopt'])

    def test_synthetic_speedup_alone_never_authorizes_adoption(self):
        from experiment import adoption_decision
        self.assertFalse(adoption_decision([10]*7,[8]*7,True)['adopt'])
        self.assertTrue(adoption_decision([10]*7,[8]*7,True,real_validation_passed=True)['adopt'])

    def test_training_stability_requires_both_orders_to_improve(self):
        from experiment import stability_decision
        self.assertFalse(stability_decision({'benchmark_candidate':True,'speedup':1.2}, {'benchmark_candidate':False,'speedup':0.99})['recommend_isolated_integration'])
        self.assertTrue(stability_decision({'benchmark_candidate':True,'speedup':1.2}, {'benchmark_candidate':True,'speedup':1.1})['recommend_isolated_integration'])

    def test_decision_requires_margin_and_samples(self):
        from experiment import adoption_decision
        self.assertFalse(adoption_decision([10],[5],True)['adopt'])
        self.assertFalse(adoption_decision([10]*7,[9.9]*7,True)['adopt'])
        self.assertTrue(adoption_decision([10]*7,[8]*7,True,real_validation_passed=True)['adopt'])

class OptimizerTests(unittest.TestCase):
    def test_fused_adamw_preserves_parameters_and_state_with_scheduled_lr(self):
        from experiment import make_optimizer
        rng=torch.Generator(device='cpu').manual_seed(456)
        original=torch.nn.Parameter(torch.randn(13,7,generator=rng))
        candidate=torch.nn.Parameter(original.detach().clone())
        a=make_optimizer([original],fused=None);b=make_optimizer([candidate],fused=True)
        for step in range(12):
            gradient=torch.randn(original.shape,generator=rng)
            original.grad=gradient.clone();candidate.grad=gradient.clone()
            for opt in [a,b]:opt.param_groups[0]['lr']=1e-5*(1+step)/12
            a.step();b.step()
        torch.testing.assert_close(candidate,original,rtol=2e-5,atol=2e-6)
        for key in ['exp_avg','exp_avg_sq','step']:
            torch.testing.assert_close(b.state[candidate][key],a.state[original][key],rtol=2e-5,atol=2e-6)

@unittest.skipUnless(os.environ.get('RUN_MPS_ACCEL_TESTS')=='1','requires exclusive MPS after trainer terminal state')
class FusedMPSOptimizerTests(unittest.TestCase):
    def test_mps_fused_adamw_state_and_parameter_parity(self):
        from experiment import make_optimizer
        from accelerator_guard import assert_training_finished
        assert_training_finished()
        rng=torch.Generator(device='cpu').manual_seed(789)
        host=torch.randn(13,7,generator=rng)
        original=torch.nn.Parameter(host.to('mps'))
        candidate=torch.nn.Parameter(host.clone().to('mps'))
        a=make_optimizer([original],fused=None);b=make_optimizer([candidate],fused=True)
        for step in range(12):
            gradient=torch.randn(host.shape,generator=rng)
            original.grad=gradient.to('mps');candidate.grad=gradient.clone().to('mps')
            for opt in [a,b]:opt.param_groups[0]['lr']=1e-5*(1+step)/12
            a.step();b.step()
        torch.testing.assert_close(candidate.cpu(),original.cpu(),rtol=2e-5,atol=2e-6)
        for key in ['exp_avg','exp_avg_sq','step']:
            torch.testing.assert_close(b.state[candidate][key].cpu(),a.state[original][key].cpu(),rtol=2e-5,atol=2e-6)

if __name__=='__main__':unittest.main()
