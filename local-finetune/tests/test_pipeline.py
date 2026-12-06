import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from pipeline import inspect_images, validate_label, export_records
except ImportError:
    inspect_images = validate_label = export_records = None


class DataTests(unittest.TestCase):
    def test_duplicates_share_id_and_split(self):
        self.assertTrue(callable(inspect_images), 'inventory missing')
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            Image.new('RGB', (120, 50), 'white').save(p / 'red-1.png')
            (p / 'blue-2.png').write_bytes((p / 'red-1.png').read_bytes())
            rows = inspect_images(p, set())
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]['sources']), 2)
            self.assertEqual(rows, inspect_images(p, set()))
            self.assertEqual(inspect_images(p, {rows[0]['id']})[0]['split'], 'test')

    def test_label_needs_review_and_consistent_colors(self):
        self.assertTrue(callable(validate_label), 'label validation missing')
        row = {'id': 'a', 'split': 'train', 'image': 'images/a.png'}
        label = {'id': 'a', 'text': 'A税', 'colors': ['red', 'blue'],
                 'target_color': 'red', 'answer': 'A', 'status': 'reviewed'}
        self.assertEqual(validate_label(row, label, set('A税'))['text'], 'A税')
        for update in [{'status': 'suggested'}, {'colors': ['red']}, {'answer': '税'},
                       {'text': 'B税'}, {'text': ''}]:
            with self.assertRaises(ValueError):
                validate_label(row, {**label, **update}, set('A税'))

    def test_export_preserves_split_rejects_escape_and_empty_target(self):
        self.assertTrue(callable(export_records), 'export missing')
        row = {'id': 'a', 'split': 'test', 'image': 'images/a.png'}
        label = {'id': 'a', 'text': 'A', 'colors': ['blue'], 'target_color': 'red',
                 'answer': '', 'status': 'reviewed'}
        with tempfile.TemporaryDirectory() as d:
            result = export_records([row], {'a': label}, set('A'), Path(d))
            self.assertEqual(result['test'], 1)
            self.assertEqual(result['train'], 0)
            self.assertEqual(result['empty_targets'], 1)
            self.assertIn('images/a.png\tA', (Path(d) / 'test.txt').read_text())
            with self.assertRaises(ValueError):
                export_records([{**row, 'image': '../escape.png'}], {'a': label}, set('A'), Path(d))

    def test_unreadable_is_preserved_but_not_trained(self):
        self.assertTrue(callable(export_records))
        with tempfile.TemporaryDirectory() as d:
            result = export_records([{'id': 'a', 'split': 'train', 'image': 'images/a.png'}],
                {'a': {'id': 'a', 'status': 'unreadable'}}, set('A'), Path(d))
            self.assertEqual(result['train'], 0)
            self.assertEqual(result['unreadable'], 1)


if __name__ == '__main__':
    unittest.main()
