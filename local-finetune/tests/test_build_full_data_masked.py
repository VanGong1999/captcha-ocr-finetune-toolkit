"""Behavioral fixtures: real pixel filtering, no model or GPU required."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from build_full_data_masked import build
except ImportError:
    build = None
from evaluation_data import read_records


class MaskedDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source'
        (self.source / 'images').mkdir(parents=True)
        self.rows, self.labels = [], []
        self.out, self.report = self.root / 'out', self.root / 'report'

    def add(self, split, text='AB', colors=('black', 'red'), mode='all', pixels=None):
        if pixels is None:
            pixels = np.full((8, 8, 3), 255, np.uint8)
            pixels[0, 0] = [10 + len(self.rows), 10, 10]
            pixels[0, 1] = [0, 0, 220]
        ok, encoded = cv2.imencode('.png', pixels)
        self.assertTrue(ok)
        data = encoded.tobytes()
        ident = hashlib.sha256(data).hexdigest()
        image = f'images/{ident}.png'
        (self.source / image).write_bytes(data)
        self.rows.append(dict(id=ident, image=image, split=split, requested_modes=[mode]))
        self.labels.append(dict(id=ident, text=text, colors=list(colors), status='reviewed',
                                answer=text if mode == 'all' else ''.join(c for c, col in zip(text, colors) if col == mode),
                                target_color=mode))
        return ident, pixels

    def run_build(self, disputed=()):
        self.assertTrue(callable(build), 'masked dataset builder missing')
        (self.source / 'frozen-manifest.json').write_text(json.dumps(self.rows))
        # TEST payload deliberately cannot be decoded: builder must skip it before JSON parsing.
        lines = [json.dumps(r, ensure_ascii=False) for r in self.labels]
        for i, row in enumerate(self.rows):
            if row['split'] == 'test':
                lines[i] = '{"id": "' + row['id'] + '", "text": THIS_TEST_TRUTH_MUST_NOT_BE_PARSED'
        annotations = self.source / 'annotations-snapshot.jsonl'
        annotations.write_text('\n'.join(lines) + '\n')
        digest = hashlib.sha256(annotations.read_bytes()).hexdigest()
        proposals = self.root / 'proposals.json'
        proposals.write_text(json.dumps(dict(source_annotations_sha256=digest,
            proposals=[dict(id=i) for i in disputed])))
        result = build(self.source, self.out, self.report, proposals)
        return result, json.loads((self.out / 'manifest.json').read_text())

    def test_missing_builder_contract(self):
        self.assertTrue(callable(build), 'masked dataset builder missing')

    def test_true_black_mask_and_substring_parent_split_val_unchanged(self):
        parent, pixels = self.add('train')
        val, _ = self.add('val', mode='red')
        self.add('test')
        report, records = self.run_build()
        self.assertEqual(len(records), 3)
        masked = next(r for r in records if r['view'] == 'black')
        self.assertEqual((masked['parent_id'], masked['split'], masked['text'], masked['answer']), (parent, 'train', 'A', 'A'))
        actual = cv2.imread(str(self.out / masked['image']))
        self.assertEqual(actual[0, 0].tolist(), pixels[0, 0].tolist())
        self.assertEqual(actual[0, 1].tolist(), [255, 255, 255])
        self.assertEqual(actual[2, 2].tolist(), [255, 255, 255])
        self.assertEqual(masked['id'], hashlib.sha256((self.out / masked['image']).read_bytes()).hexdigest())
        vals = read_records(self.out, 'reviewed', 'val')
        self.assertEqual(len(vals), 1)
        self.assertEqual((vals[0]['id'], vals[0]['target_color'], vals[0]['answer']), (val, 'red', 'B'))
        self.assertEqual((self.out / 'test.txt').read_text(), '')
        self.assertTrue(all(r['truth_status'] == 'reviewed' and r['included'] for r in records))
        self.assertTrue(all(r['source_annotation']['id'] == r['parent_id'] for r in records))

    def test_disputed_and_empty_and_absent_masks_keep_originals_and_files(self):
        disputed, _ = self.add('train')
        self.add('train', mode='blue')  # empty target
        white = np.full((9, 9, 3), 255, np.uint8)
        absent, _ = self.add('train', text='CD', colors=('blue', 'black'), mode='blue', pixels=white)
        report, records = self.run_build([disputed])
        self.assertEqual(len(records), 3)
        self.assertTrue(all(r['view'] == 'full' for r in records))
        self.assertEqual({r['text'] for r in records}, {'AB', 'CD'})
        reasons = {r['reason'] for r in report['exclusions']}
        self.assertTrue({'known_disputed_color', 'empty_target', 'mask_absent'} <= reasons)
        for row in report['exclusions']:
            if row.get('image'):
                self.assertTrue((self.out / row['image']).is_file())
        self.assertFalse(any(r['parent_id'] == disputed and r['view'] != 'full' for r in report['candidates']))

    def test_cross_split_pixels_protected_even_when_file_encoding_differs(self):
        parent, original = self.add('train')
        filtered = np.full_like(original, 255)
        filtered[0, 0] = original[0, 0]
        val, _ = self.add('val', text='A', colors=('black',), pixels=filtered)
        # Store protected original with a different encoding from cv2 default.
        cv2.imwrite(str(self.source / self.rows[-1]['image']), filtered, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        new = hashlib.sha256((self.source / self.rows[-1]['image']).read_bytes()).hexdigest()
        old_path = self.source / self.rows[-1]['image']
        new_path = self.source / f'images/{new}.png'
        old_path.rename(new_path)
        self.rows[-1].update(id=new, image=f'images/{new}.png')
        self.labels[-1]['id'] = new
        report, records = self.run_build()
        self.assertFalse(any(r['parent_id'] == parent and r['view'] != 'full' for r in records))
        self.assertTrue(any(r['reason'] == 'cross_split_pixels' for r in report['exclusions']))

    def test_training_conflicting_derived_pixels_all_excluded(self):
        _, image = self.add('train')
        second = image.copy(); second[0, 1] = [0, 0, 200]
        self.add('train', text='XY', pixels=second)
        report, records = self.run_build()
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r['view'] == 'full' for r in records))
        self.assertEqual(sum(r['reason'] == 'conflicting_train_pixels' for r in report['exclusions']), 2)

    def test_same_text_derived_pixels_deduplicated(self):
        _, image = self.add('train')
        second = image.copy(); second[0, 1] = [0, 0, 200]
        self.add('train', pixels=second)
        report, records = self.run_build()
        self.assertEqual(len(records), 3)
        self.assertEqual(sum(r['reason'] == 'duplicate_train_pixels' for r in report['exclusions']), 1)

    def test_append_only_review_history_uses_latest_annotation(self):
        ident, _ = self.add('train')
        previous = dict(self.labels[0], text='XY', answer='XY')
        self.labels.insert(0, previous)
        report, records = self.run_build()
        self.assertEqual(next(r['text'] for r in records if r['view'] == 'full'), 'AB')
        self.assertEqual(next(r['text'] for r in records if r['view'] == 'black'), 'A')

    def test_unreadable_val_original_still_protects_pixel_split(self):
        parent, image = self.add('train')
        filtered = np.full_like(image, 255)
        filtered[0, 0] = image[0, 0]
        self.add('val', pixels=filtered)
        self.labels[-1]['status'] = 'unreadable'
        report, records = self.run_build()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['view'], 'full')
        self.assertTrue(any(r['reason'] == 'cross_split_pixels' for r in report['exclusions']))

    def test_output_overwrite_refused(self):
        self.add('train')
        self.run_build()
        marker = self.out / 'sentinel'; marker.write_text('keep')
        with self.assertRaises(FileExistsError):
            build(self.source, self.out, self.report, self.root / 'proposals.json')
        self.assertEqual(marker.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
