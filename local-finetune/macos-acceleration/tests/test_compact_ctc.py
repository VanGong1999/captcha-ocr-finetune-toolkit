import os
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from ctc_tokens import decode_probabilities

class CompactTests(unittest.TestCase):
    def test_preserves_blank_repeats_uppercase_and_confidence(self):
        from compact_ctc import compact_softmax,decode_compact
        x=torch.full((2,8,5),-7.)
        for b,indices in enumerate([[0,1,1,0,1,2,2,3],[4,4,0,0,2,0,2,2]]):
            for t,i in enumerate(indices):x[b,t,i]=float(t)/5+1
        chars=['','a','B','c','D'];scores,indices=compact_softmax(x)
        expected=decode_probabilities(x.softmax(-1).numpy(),chars)
        actual=decode_compact(scores.numpy(),indices.numpy(),chars)
        self.assertEqual(actual,expected)

    def test_compact_cpu_handles_arbitrary_batch_and_ties(self):
        from compact_ctc import compact_softmax
        x=torch.zeros(3,40,3635);prob,indices=compact_softmax(x)
        self.assertEqual(tuple(prob.shape),(3,40));self.assertTrue(torch.equal(indices,torch.zeros_like(indices)))
        torch.testing.assert_close(prob,torch.full_like(prob,1/3635))

@unittest.skipUnless(os.environ.get('RUN_MPS_ACCEL_TESTS')=='1','requires exclusive MPS after trainer terminal state')
class CompactMetalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from accelerator_guard import assert_training_finished
        assert_training_finished()

    def test_compact_outputs_match_native_softmax_and_argmax(self):
        from compact_ctc import compact_softmax
        rng=torch.Generator(device='cpu').manual_seed(123)
        for shape in [(1,40,3635),(8,40,3635),(3,17,33)]:
            for scale in (0.,1.,100.):
                x=torch.randn(shape,generator=rng)*scale
                probabilities=x.softmax(-1);p,i=compact_softmax(x.to('mps'))
                torch.testing.assert_close(p.cpu(),probabilities.max(-1).values,atol=3e-6,rtol=2e-5)
                self.assertTrue(torch.equal(i.cpu(),probabilities.argmax(-1)))

    def test_near_tie_after_softmax_rounding_preserves_first_index_and_ctc(self):
        from compact_ctc import compact_softmax,decode_compact
        # Tiny positive/negative differences change raw-logit argmax but round
        # to equal FP32 native probabilities. Include blank/class transitions.
        rows=[[0.,1e-8,-20.],[1e-8,0.,-20.],[-1e-8,0.,-20.],
              [-20.,0.,1e-8],[-20.,-1e-8,0.],[0.,-1e-8,-20.]]
        for columns in [3,3635]:
            host=torch.full((1,len(rows),columns),-100.)
            host[0,:,:3]=torch.tensor(rows)
            logits=host.to('mps');native=logits.softmax(-1)
            p,i=compact_softmax(logits)
            self.assertTrue(torch.equal(i,native.argmax(-1)))
            torch.testing.assert_close(p,native.max(-1).values,rtol=2e-5,atol=3e-6)
            chars=['','a','B']+['x']*(columns-3)
            actual=decode_compact(p.cpu().numpy(),i.cpu().numpy(),chars);expected=decode_probabilities(native.cpu().numpy(),chars)
            for a,b in zip(actual,expected):
                self.assertEqual(a['raw_text'],b['raw_text']);self.assertEqual(a['text'],b['text'])
                self.assertAlmostEqual(a['confidence'],b['confidence'],places=6)

    def test_compact_strided_half_and_offset(self):
        from compact_ctc import compact_softmax
        base=torch.randn(3,7,33).to('mps')
        for x in [base[1:],base.transpose(1,2),base.to(torch.float16)]:
            p,i=compact_softmax(x);ref=x.softmax(-1)
            torch.testing.assert_close(p,ref.max(-1).values,rtol=3e-5,atol=3e-6)
            self.assertTrue(torch.equal(i,ref.argmax(-1)))

    def test_compact_nonfinite_and_requires_grad_contract(self):
        from compact_ctc import compact_softmax
        x=torch.tensor([[float('nan'),1,2],[float('inf'),1,2],[-float('inf')]*3,[1,-float('inf'),2]],device='mps')
        p,i=compact_softmax(x);ref=x.softmax(-1)
        torch.testing.assert_close(p,ref.max(-1).values,equal_nan=True);self.assertTrue(torch.equal(i,ref.argmax(-1)))
        with self.assertRaisesRegex(ValueError,'inference'):
            compact_softmax(torch.randn(1,3,device='mps',requires_grad=True))

if __name__=='__main__':unittest.main()
