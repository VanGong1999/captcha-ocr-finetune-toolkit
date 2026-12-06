"""Final selection must distinguish blank matches and rejected suggestions."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from color_experiments_batch import business_metrics

class BusinessMetricTests(unittest.TestCase):
 def test_blank_and_needs_review_matches_do_not_count_as_accepted(self):
  predictions=[dict(answer='',status='needs_review'),dict(answer='A',status='suggested'),dict(answer='B',status='needs_review'),dict(answer='D',status='suggested')]
  result=business_metrics(['','A','B','C'],predictions,['blue','red','black','yellow'])
  self.assertEqual(result['exact'],3)
  self.assertEqual(result['nonempty_exact'],2)
  self.assertEqual(result['nonempty_accepted_exact'],1)
  self.assertEqual(result['empty_prediction_count'],1)
  self.assertEqual(result['empty_truth_count'],1)
  self.assertEqual(result['needs_review_count'],2)
  self.assertEqual(result['by_color']['black']['exact'],1)
  self.assertEqual(result['by_color']['black']['nonempty_accepted_exact'],0)

if __name__=='__main__':unittest.main()
