"""CPU contract tests plus explicitly gated, exclusive-device GPU tests."""
import os
import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class ContractTests(unittest.TestCase):
    def test_module_exists_without_compiling_or_selecting_gpu(self):
        import metal_row_norm
        before=metal_row_norm._library
        import importlib
        self.assertIs(importlib.import_module('metal_row_norm')._library,before)

    def test_cpu_fallback_matches_forward_and_gradient(self):
        from metal_row_norm import row_log_softmax, row_softmax
        for fn,ref in [(row_log_softmax,torch.log_softmax),(row_softmax,torch.softmax)]:
            for dtype in (torch.float16,torch.float32,torch.float64):
                x=torch.randn(2,7,13,dtype=dtype,requires_grad=True)
                r=x.detach().clone().requires_grad_(); g=torch.randn_like(x)
                y=fn(x); expected=ref(r,-1)
                torch.testing.assert_close(y,expected)
                torch.testing.assert_close(torch.autograd.grad(y,x,g)[0],torch.autograd.grad(expected,r,g)[0])

    def test_noncontiguous_and_empty_fallback_match_native(self):
        from metal_row_norm import row_log_softmax
        for x in [torch.randn(2,13,7).transpose(1,2),torch.randn(0,40,3635)]:
            torch.testing.assert_close(row_log_softmax(x),x.log_softmax(-1))

    def test_trainer_detection_handles_both_device_syntaxes_and_default(self):
        from accelerator_guard import is_mps_training_command
        for command in ['python /tmp/mps_train.py --device mps', 'python /tmp/mps_train.py --device=mps',
                        'python /tmp/mps_train.py --device=mps:0', 'python /tmp/mps_train.py --batch 8']:
            self.assertTrue(is_mps_training_command(command),command)
        for command in ['python /tmp/mps_train.py --device cpu','python /tmp/mps_train.py --device=cpu',
                        'python /tmp/experiment.py --device=mps']:
            self.assertFalse(is_mps_training_command(command),command)

    def test_guard_refuses_a_live_trainer(self):
        from accelerator_guard import assert_training_finished
        with self.assertRaisesRegex(RuntimeError,'live'):
            assert_training_finished(pid=os.getpid(),exit_paths=[])

    def test_guard_requires_a_terminal_record_even_with_dead_pid(self):
        from accelerator_guard import assert_training_finished
        with self.assertRaisesRegex(RuntimeError,'terminal'):
            assert_training_finished(pid=2**30,exit_paths=[])

@unittest.skipUnless(os.environ.get('RUN_MPS_ACCEL_TESTS')=='1','requires exclusive MPS after trainer terminal state')
class MetalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from accelerator_guard import assert_training_finished
        assert_training_finished()
        if not torch.backends.mps.is_available():raise unittest.SkipTest('MPS unavailable')

    def test_real_shapes_output_and_first_gradient(self):
        from metal_row_norm import row_log_softmax,row_softmax
        generator=torch.Generator(device='cpu').manual_seed(8675309)
        for shape in [(1,40,3635),(8,40,3635),(1,40,120),(3,17,33),(2,1)]:
            for scale in [1.,100.]:
                original=torch.randn(shape,generator=generator)*scale
                gradient=torch.randn(shape,generator=generator)
                for fn,ref in [(row_log_softmax,torch.log_softmax),(row_softmax,torch.softmax)]:
                    x=original.to('mps').requires_grad_();r=original.clone().requires_grad_()
                    y=fn(x);expected=ref(r,-1)
                    torch.testing.assert_close(y.cpu(),expected,rtol=2e-5,atol=3e-5)
                    got=torch.autograd.grad(y,x,gradient.to('mps'))[0].cpu()
                    want=torch.autograd.grad(expected,r,gradient)[0]
                    torch.testing.assert_close(got,want,rtol=5e-4,atol=5e-5)

    def test_nonfinite_semantics(self):
        from metal_row_norm import row_log_softmax,row_softmax
        x=torch.tensor([[float('nan'),1,2],[float('inf'),1,2],[-float('inf')]*3,[1,-float('inf'),2]])
        for fn,ref in [(row_log_softmax,torch.log_softmax),(row_softmax,torch.softmax)]:
            torch.testing.assert_close(fn(x.to('mps')).cpu(),ref(x,-1),equal_nan=True)


    def test_half_fallback_and_contiguous_storage_offset(self):
        from metal_row_norm import row_log_softmax,row_softmax
        host=torch.randn(3,7,33)
        for fn,ref in [(row_log_softmax,torch.log_softmax),(row_softmax,torch.softmax)]:
            base=host.to('mps');x=base[1:]
            self.assertTrue(x.is_contiguous());self.assertGreater(x.storage_offset(),0)
            torch.testing.assert_close(fn(x).cpu(),ref(host[1:],-1),rtol=2e-5,atol=3e-5)
            half=x.to(torch.float16).requires_grad_()
            y=fn(half);expected=ref(half,-1)
            torch.testing.assert_close(y,expected)
            torch.testing.assert_close(torch.autograd.grad(y.sum(),half)[0],torch.autograd.grad(expected.sum(),half)[0])

    def test_queued_autograd_buffer_lifetime(self):
        from metal_row_norm import row_log_softmax
        pending=[]
        for seed in range(12):
            rng=torch.Generator(device='cpu').manual_seed(seed)
            host=torch.randn(2,40,3635,generator=rng)
            x=host.to('mps').requires_grad_()
            out=row_log_softmax(x)
            grad=torch.autograd.grad(out.square().mean(),x)[0]
            pending.append((host,grad))
            del x,out
        torch.mps.synchronize()
        for host,got in pending:
            ref=host.requires_grad_();want=torch.autograd.grad(ref.log_softmax(-1).square().mean(),ref)[0]
            torch.testing.assert_close(got.cpu(),want,rtol=5e-4,atol=5e-6)

    def test_noncontiguous_mps_uses_native(self):
        from metal_row_norm import row_log_softmax
        x=torch.randn(2,11,7).to('mps').transpose(1,2).requires_grad_()
        torch.testing.assert_close(row_log_softmax(x),x.log_softmax(-1))

if __name__=='__main__': unittest.main()
