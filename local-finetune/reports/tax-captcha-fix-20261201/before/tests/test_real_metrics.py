import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from real_metrics import summarize
except ImportError:
    summarize = None


class RealMetricTests(unittest.TestCase):
    def test_empty_prediction_requires_review_even_when_noise_mask_exists(self):
        self.assertTrue(callable(summarize))
        result=summarize([dict(truth='',raw_prediction='',status='suggested',color='yellow')])
        self.assertEqual(result['uppercase_exact'],1)
        self.assertEqual(result['accepted_exact'],0)
        self.assertEqual(result['needs_review'],1)

    def test_case_policy_and_review_abstentions_are_reported_separately(self):
        self.assertTrue(callable(summarize), 'real-data metrics missing')
        rows = [dict(truth='AY', raw_prediction='Ay', status='suggested', color='red'),
                dict(truth='', raw_prediction='', status='needs_review', color='blue'),
                dict(truth='AA', raw_prediction='A', status='suggested', color='red')]
        result = summarize(rows)
        self.assertEqual(result['raw_case_exact'], 1)
        self.assertEqual(result['uppercase_exact'], 2)
        self.assertEqual(result['accepted_exact'], 1)
        self.assertEqual(result['needs_review'], 1)
        self.assertEqual(result['cer'], .25)
