"""Freeze contracts: protect old holdouts and reject incompatible pixel truth."""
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
    from prepare_reviewed3291 import prepare
except ImportError:
    prepare = None
from evaluation_data import read_records


class ReviewedFreezeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old, self.live, self.exposed = [self.root / x for x in ('old', 'live', 'exposed')]
        for p in (self.old, self.live, self.exposed):
            (p / 'images').mkdir(parents=True)
        self.rows = {p: [] for p in (self.old, self.live, self.exposed)}
        self.labels = {p: [] for p in self.rows}
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps({'character_list': ['blank', 'A', 'B', '中']}))
        self.out, self.report = self.root / 'output', self.root / 'audit'

    def add(self, source, index, text='AB', split='test', suffix='.png', status='reviewed'):
        pixels = np.full((12, 12, 3), 255, np.uint8)
        pixels[0, 0] = [index, 30, 30]
        pixels[1, 1] = [0, 0, 230]
        ok, data = cv2.imencode(suffix, pixels)
        self.assertTrue(ok)
        ident = hashlib.sha256(data.tobytes()).hexdigest()
        image = f'images/{ident}{suffix}'
        (source / image).write_bytes(data.tobytes())
        self.rows[source].append(dict(id=ident, image=image, split=split,
            requested_modes=['all'], source_prompt='请输入验证码文字'))
        self.labels[source].append(dict(id=ident, text=text, colors=['black'] * len(text),
            status=status, target_color='all', answer=text))
        return ident

    def run_prepare(self):
        self.assertTrue(callable(prepare), 'freeze builder missing')
        for p in self.rows:
            frozen = 'frozen-manifest.json' if p == self.old else 'manifest.json'
            annotation = 'annotations-snapshot.jsonl' if p == self.old else 'annotations.jsonl'
            (p / frozen).write_text(json.dumps(self.rows[p]))
            (p / annotation).write_text(''.join(json.dumps(x) + '\n' for x in self.labels[p]))
            (p / 'policy.json').write_text(json.dumps({'training_allowed': False}))
        return prepare(self.live, self.old, self.exposed, self.config, self.out, self.report)

    def test_old_holdout_overlap_and_exposed_examples_never_enter_new_holdout(self):
        # Removing pixel grouping would let an alternate PNG encoding leak across splits.
        old = self.add(self.old, 10, split='test')
        overlap = self.add(self.live, 10, suffix='.bmp')
        seen = self.add(self.live, 20)
        self.add(self.exposed, 20)
        self.add(self.live, 30, status='unreadable')
        for i in range(40, 80):
            self.add(self.live, i)
        report = self.run_prepare()
        rows = {x['id']: x for x in json.loads((self.out / 'frozen-manifest.json').read_text())}
        self.assertEqual(rows[old]['split'], 'test')
        self.assertEqual(rows[overlap]['split'], 'test')
        self.assertEqual(rows[seen]['split'], 'train')
        self.assertEqual(len(rows), 43)
        self.assertEqual(report['unreadable_count'], 1)
        image_audit = json.loads((self.report / 'original-image-index.json').read_text())
        unreadable = [r for r in image_audit if r['latest_status'] == 'unreadable']
        self.assertEqual(len(unreadable), 1)
        self.assertEqual(len(unreadable[0]['pixel_sha256']), 64)
        self.assertGreater(len(read_records(self.out, 'reviewed', 'val')), 0)
        self.assertEqual(json.loads((self.live / 'policy.json').read_text()), {'training_allowed': False})
        self.assertEqual((self.out / 'source-snapshots/live/annotations.jsonl').read_bytes(),
                         (self.live / 'annotations.jsonl').read_bytes())
        self.assertTrue(all(x['evaluation_label'] == 'model-assisted human reviewed' for x in rows.values()))
        self.assertEqual(report['cross_split_pixel_groups'], [])
        with self.assertRaises(FileExistsError):
            prepare(self.live, self.old, self.exposed, self.config, self.out, self.report)

    def test_conflicting_truth_same_pixels_stops_after_audit_without_training_dataset(self):
        self.add(self.old, 10, split='train')
        self.add(self.live, 10, text='BA', suffix='.bmp')
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.run_prepare()
        audit = json.loads((self.report / 'audit.json').read_text())
        self.assertEqual(len(audit['label_conflicts']), 1)
        self.assertFalse((self.out / 'train.txt').exists())

    def test_missing_model_character_is_audited_without_discarding_reviewed_truth(self):
        self.add(self.live, 20, text='抉')
        self.add(self.exposed, 20, text='抉')
        report = self.run_prepare()
        self.assertEqual(report['character_coverage']['unsupported_live_reviewed'], ['抉'])
        self.assertEqual(report['unsupported_characters_by_split']['train'], ['抉'])
        rows = read_records(self.out, 'reviewed', 'train')
        self.assertEqual(rows[0]['text'], '抉')

    def test_wrong_requested_answer_is_never_silently_corrected(self):
        self.add(self.live, 20)
        self.labels[self.live][0]['answer'] = 'BA'
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.run_prepare()
        audit = json.loads((self.report / 'audit.json').read_text())
        self.assertEqual(audit['validation_errors'][0]['reason'], 'answer_mismatch')
        self.assertFalse((self.out / 'frozen-manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
