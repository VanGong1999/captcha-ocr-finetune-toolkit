import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from derive import derive


class DerivationTests(unittest.TestCase):
    def test_annotation_extra_fields_cannot_override_frozen_test_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'source'; source.mkdir()
            Image.new('RGB', (4, 4), (200, 0, 0)).save(source / 'a.png')
            (source / 'frozen-manifest.json').write_text(json.dumps([{'id': 'a', 'image': 'a.png', 'split': 'test'}]))
            (source / 'annotations-snapshot.jsonl').write_text(json.dumps(dict(id='a', text='A', colors=['red'],
                status='reviewed', target_color='red', answer='A', split='train')) + '\n')
            derive(source, root / 'derived')
            self.assertEqual((root / 'derived/train.txt').read_text(), '')
            self.assertTrue((root / 'derived/test.txt').read_text())

    def test_identical_filtered_pixels_do_not_cross_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'source'; source.mkdir()
            Image.new('RGB', (4, 4), (200, 0, 0)).save(source / 'a.png')
            rows = [dict(image='a.png', sha256=split, split=split, text='A', colors=['red'],
                         truth_status='synthetic_known') for split in ['train', 'val']]
            (source / 'manifest.json').write_text(json.dumps(rows))
            derive(source, root / 'derived')
            # All copies remain on disk, but train list must exclude pixels already in val.
            self.assertEqual((root / 'derived/train.txt').read_text(), '')
            self.assertTrue((root / 'derived/val.txt').read_text())
            self.assertEqual(len(list((root / 'derived/images').glob('*.png'))), 4)
