import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from ctc_compact_cache import pack_ctc, compact_ctc
from certified_average import average

class CertifiedAverageTests(unittest.TestCase):
    def test_dominant_shared_tokens_match_dense_oracle(self):
        a=np.array([[.1,.8,.1],[.9,.05,.05]])
        b=np.array([[.2,.7,.1],[.8,.1,.1]])
        p,proof=average([pack_ctc(x,[range(3)],top_k=1) for x in [a,b]])
        self.assertTrue(proof['certified'])
        dense=(a+b)/2
        np.testing.assert_array_equal(proof['winner_ids'],dense.argmax(1))
        for t,token in enumerate(proof['winner_ids']):
            self.assertAlmostEqual(p['probabilities'][t,list(p['indices']).index(token)],dense[t,token])
        np.testing.assert_allclose(compact_ctc(p).sum(1),1)

    def test_omitted_competitor_can_win_and_must_refuse(self):
        a=np.array([[.0,.51,.49],[.0,.99,.01]])
        b=np.array([[.0,.01,.99],[.0,.99,.01]])
        p,proof=average([pack_ctc(x,[range(3)],top_k=1) for x in [a,b]])
        self.assertFalse(proof['certified'])
        self.assertIn(0,proof['uncertified_frames'])
        self.assertEqual(((a+b)/2).argmax(1)[0],2)

    def test_random_certificates_are_dense_argmax_and_emission_exact(self):
        rng=np.random.default_rng(19);passed=0
        for _ in range(100):
            values=[]
            for _ in range(3):
                z=rng.normal(0,3,(6,12));z=np.exp(z-z.max(1,keepdims=True));values.append(z/z.sum(1,keepdims=True))
            packed,proof=average([pack_ctc(v,[range(12)],top_k=2) for v in values])
            if not proof['certified']:continue
            passed+=1;oracle=np.mean(values,axis=0)
            np.testing.assert_array_equal(proof['winner_ids'],oracle.argmax(1))
            for t,token in enumerate(proof['winner_ids']):
                self.assertAlmostEqual(packed['probabilities'][t,list(packed['indices']).index(token)],oracle[t,token])
        self.assertGreater(passed,0)

    def test_incompatible_classes_refused(self):
        with self.assertRaises(ValueError):
            average([pack_ctc(np.array([[.1,.9]]),[range(2)]),pack_ctc(np.array([[.1,.8,.1]]),[range(3)])])

if __name__=='__main__':unittest.main()
