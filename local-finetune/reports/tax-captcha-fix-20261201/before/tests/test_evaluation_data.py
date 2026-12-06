import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from evaluation_data import read_records
except ImportError:
    read_records = None


class EvaluationTests(unittest.TestCase):
    def test_reviewed_export_only_scores_reviewed_frozen_validation_rows(self):
        self.assertTrue(callable(read_records), 'reviewed evaluation missing')
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            rows = [dict(id='a', image='a.png', split='test'), dict(id='b', image='b.png', split='val'),
                    dict(id='c', image='c.png', split='val')]
            labels = [dict(id='a', status='reviewed', text='A', split='val', image='escape.png'),
                      dict(id='b', status='reviewed', text='B'), dict(id='c', status='unreadable')]
            (data / 'frozen-manifest.json').write_text(json.dumps(rows))
            (data / 'annotations-snapshot.jsonl').write_text(''.join(json.dumps(l)+'\n' for l in labels))
            self.assertEqual([r['id'] for r in read_records(data, 'reviewed', 'val')], ['b'])
            test = read_records(data, 'reviewed', 'test')
            self.assertEqual(test[0]['image'], 'a.png')
            self.assertEqual(test[0]['text'], 'A')
