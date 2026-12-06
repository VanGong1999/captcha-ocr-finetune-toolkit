"""Frozen synthetic TEST isolation, seeded labels, coverage and pixel defenses."""
import importlib.util
import json
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class SupplementalTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('build_supplemental_synthetic_test'), 'supplemental builder missing')
        self.m = __import__('build_supplemental_synthetic_test')

    def test_exact_strata_global_chinese_coverage_and_independent_seed(self):
        chinese = list('中文汉字语书')
        plan = self.m.make_plan(chinese, 20261208)
        self.assertEqual(plan, self.m.make_plan(chinese, 20261208))
        self.assertNotEqual(plan, self.m.make_plan(chinese, 20261209))
        self.assertEqual(Counter(row['stratum'] for row in plan),
                         {'colored_ascii4': 600, 'colored_chinese3_ascii3': 900,
                          'black_chinese1_ascii3': 750, 'black_chinese2_ascii2': 750})
        counter = Counter(c for row in plan for c in row['text'] if c in chinese)
        self.assertEqual(sum(counter.values()), 4950)
        self.assertEqual(set(counter), set(chinese))
        self.assertLessEqual(max(counter.values()) - min(counter.values()), 1)
        for row in plan:
            n = {'colored_ascii4': 0, 'colored_chinese3_ascii3': 3,
                 'black_chinese1_ascii3': 1, 'black_chinese2_ascii2': 2}[row['stratum']]
            self.assertTrue(all(c in chinese for c in row['text'][:n]))
            self.assertTrue(all(c in self.m.original.ALPHANUM for c in row['text'][n:]))
        self.assertNotEqual(self.m.derive_seed(8, 'render', 0), self.m.derive_seed(8, 'question', 0))

    def test_question_modes_are_from_mutable_color_references(self):
        ref = [['中', 1, (0, 0, 0)], ['A', 0, (255, 0, 0)],
               ['B', 0, (0, 0, 255)], ['9', 0, (255, 255, 0)]]
        modes = set()
        for seed in range(30):
            row = self.m.question_from_reference(ref, seed, black=False)
            self.assertEqual(row['text'], '中AB9')
            self.assertEqual(row['colors'], ['black', 'red', 'blue', 'yellow'])
            self.assertEqual(row['answer'], {'R': 'A', 'B': 'B', 'Y': '9'}[row['mode']])
            self.assertEqual(row['requested_modes'], [row['target_color']]); modes.add(row['mode'])
        self.assertEqual(modes, {'R', 'B', 'Y'})
        allblack = [['中', 1, (0, 0, 0)], ['A', 0, (0, 0, 0)]]
        for black in (True, False):
            row = self.m.question_from_reference(allblack, 1, black=black)
            self.assertEqual((row['mode'], row['target_color'], row['answer']), ('ALL', 'all', '中A'))
        for bad in ([], [['A', 0]], [['A', 0, (5, 5, 5)]]):
            with self.assertRaises(ValueError): self.m.question_from_reference(bad, 0, False)
        with self.assertRaises(ValueError): self.m.question_from_reference(ref, 1, True)

    def test_real_canonical_record_accepts_reference_questions_and_preserves_truth(self):
        from full_data_eval_core import canonical_record
        ref = [['中', 1, (0, 0, 0)], ['A', 0, (255, 0, 0)],
               ['B', 0, (0, 0, 255)], ['9', 0, (255, 255, 0)]]
        for seed in range(30):
            row = self.m.question_from_reference(ref, seed, black=False)
            canonical = canonical_record(row)
            self.assertEqual(canonical['target_mode'], row['target_color'])
            self.assertEqual(canonical['truth_answer'], row['answer'])
        row = self.m.question_from_reference([['中', 1, (0, 0, 0)], ['A', 0, (0, 0, 0)]], 4, True)
        self.assertEqual(canonical_record(row)['truth_answer'], '中A')

    def test_schema_correction_changes_only_requested_modes_and_checks_real_truth(self):
        from full_data_eval_core import canonical_record
        row = dict(id='unchanged', image='images/a.png', text='中AB', colors=['black', 'red', 'blue'],
                   mode='R', target_color='red', requested_modes=['R'], answer='A',
                   split='test', status='synthesized', truth_status='synthesized', data_role='synthetic_stress_test',
                   render_seed=123, question_seed=456)
        original = json.dumps(row, sort_keys=True)
        result = self.m.canonicalize_rows([row])[0]
        self.assertEqual(json.dumps(row, sort_keys=True), original)
        self.assertEqual(result['requested_modes'], ['red'])
        self.assertEqual({key for key in row if result[key] != row[key]}, {'requested_modes'})
        self.assertEqual(canonical_record(result)['truth_answer'], row['answer'])
        with self.assertRaises(ValueError): self.m.canonicalize_rows([{**row, 'answer': 'WRONG'}])
        with self.assertRaises(ValueError): self.m.canonicalize_rows([{**row, 'target_color': 'blue'}])

    def test_correction_copies_images_preserves_parent_and_never_renders(self):
        from full_data_eval_core import canonical_record
        counts = {key: 1 for key in self.m.COUNTS}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); parent = root / 'parent'
            self.m.generate(parent, root / 'parent-report', [], counts=counts)
            rows = json.loads((parent / 'manifest.json').read_text())
            for row in rows: row['requested_modes'] = [row['mode']]
            (parent / 'manifest.json').write_bytes(self.m.encoded(rows))
            prov = json.loads((parent / 'provenance.json').read_text())
            prov['manifest_sha256'] = hashlib.sha256((parent / 'manifest.json').read_bytes()).hexdigest()
            (parent / 'provenance.json').write_bytes(self.m.encoded(prov))
            snapshot = root / 'old-builder.py'; snapshot.write_bytes(Path(self.m.__file__).read_bytes())
            before = {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob('*') if p.is_file()}
            with patch.object(self.m.original.OriginalStyleGenerator, 'render', side_effect=AssertionError('render called')), \
                 patch.object(self.m.black4.BlackChinese4Generator, 'render', side_effect=AssertionError('render called')):
                result = self.m.correct_schema(parent, root/'out', root/'report', snapshot)
            self.assertEqual(result['images_rerendered'], 0)
            corrected = json.loads((root/'out/manifest.json').read_text())
            for old, new in zip(rows, corrected):
                self.assertEqual({k: v for k, v in old.items() if k != 'requested_modes'},
                                 {k: v for k, v in new.items() if k != 'requested_modes'})
                self.assertEqual(canonical_record(new)['truth_answer'], old['answer'])
                self.assertEqual((parent/old['image']).read_bytes(), (root/'out'/new['image']).read_bytes())
            self.assertEqual(before, {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob('*') if p.is_file()})
            with self.assertRaises(FileExistsError): self.m.correct_schema(parent, root/'out', root/'report', snapshot)
            self.assertEqual((parent/'design-policy.json').read_bytes(), (root/'out/design-policy.json').read_bytes())

    def test_small_generation_freezes_policy_synthetic_truth_and_refuses_reuse(self):
        counts = {'colored_ascii4': 2, 'colored_chinese3_ascii3': 2,
                  'black_chinese1_ascii3': 2, 'black_chinese2_ascii2': 2}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.m.generate(root/'a', root/'report-a', [], counts=counts)
            self.m.generate(root/'b', root/'report-b', [], counts=counts)
            rows = json.loads((root/'a/manifest.json').read_text())
            self.assertEqual((root/'a/manifest.json').read_bytes(), (root/'b/manifest.json').read_bytes())
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual(row['split'], 'test')
                self.assertEqual(row['status'], 'synthesized')
                self.assertEqual(row['truth_status'], 'synthesized')
                self.assertEqual(row['data_role'], 'synthetic_stress_test')
                self.assertTrue(row['answer'])
                self.assertEqual((root/'a'/row['image']).read_bytes(), (root/'b'/row['image']).read_bytes())
            self.assertTrue((root/'report-a/design-policy.json.sha256').is_file())
            before = (root/'report-a/design-policy.json').read_bytes()
            with self.assertRaises(FileExistsError): self.m.generate(root/'a', root/'report-a', [], counts=counts)
            self.assertEqual(before, (root/'report-a/design-policy.json').read_bytes())
            with self.assertRaises(FileExistsError): self.m.generate(root/'c', root/'report-a', [], counts=counts)
            with self.assertRaisesRegex(ValueError, 'old|Duplicate'):
                self.m.generate(root/'collision', root/'report-c', [root/'a/images'], counts=counts)
            self.assertFalse((root/'collision/manifest.json').exists())


if __name__ == '__main__': unittest.main()
