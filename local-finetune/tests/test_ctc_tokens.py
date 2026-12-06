import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    from ctc_tokens import encode_texts,decode_probabilities
except ImportError:
    encode_texts=decode_probabilities=None


class TokenTests(unittest.TestCase):
    def test_encode_preserves_repeats_and_rejects_unknown(self):
        self.assertTrue(callable(encode_texts),'token encoding missing')
        encoded,lengths=encode_texts(['AA中','A'],['blank','A','中'])
        self.assertEqual(encoded,[[1,1,2],[1]])
        self.assertEqual(lengths,[3,1])
        with self.assertRaises(ValueError):encode_texts(['X'],['blank','A'])
        with self.assertRaises(ValueError):encode_texts([''],['blank','A'])

    def test_decode_handles_repeat_blank_and_case(self):
        self.assertTrue(callable(decode_probabilities),'token decoding missing')
        p=np.zeros((1,6,3),dtype='float32')
        for t,c in enumerate([1,1,0,1,2,2]):p[0,t,c]=1
        self.assertEqual(decode_probabilities(p,['blank','y','中'])[0]['text'],'YY中')
