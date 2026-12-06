from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class ModelProbabilityTests(unittest.TestCase):
    def adapter(self):
        try:
            from model_probability_adapter import normalize_model_probabilities
        except ImportError:
            self.fail('Model softmax roundoff adapter is missing')
        return normalize_model_probabilities

    def test_small_softmax_roundoff_normalizes_without_changing_ranking_or_input(self):
        p=np.array([[1.,.0000809],[.2,.7999999]],dtype=np.float32);before=p.copy()
        result=self.adapter()(p)
        np.testing.assert_allclose(result.sum(-1),1.,rtol=0,atol=1e-15)
        np.testing.assert_array_equal(result.argmax(-1),p.argmax(-1))
        self.assertAlmostEqual(result[0,0]/result[0,1],float(p[0,0])/float(p[0,1]))
        np.testing.assert_array_equal(p,before)

    def test_invalid_or_nonprobability_outputs_refuse(self):
        for p in (np.array([[0.,0.]]),np.array([[.8,.8]]),np.array([[-.1,1.]]),
                  np.array([[np.nan,1.]]),np.array([1.,0.])):
            with self.subTest(p=p),self.assertRaises(ValueError):self.adapter()(p)

    def test_batch_shape_is_retained(self):
        result=self.adapter()(np.full((2,3,4),.25,np.float32))
        self.assertEqual(result.shape,(2,3,4));self.assertEqual(result.dtype,np.float64)


if __name__=='__main__':unittest.main()
