"""Temporary fixtures only: never load a model or touch real TEST images."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import generate_full_data_proposals as worker
except ImportError:
    worker = None


class FullDataProposalTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(worker, 'isolated full-data proposal worker is missing')
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / 'data'; self.data.mkdir()
        (self.data / 'images').mkdir()
        (self.data / 'policy.json').write_text(json.dumps(dict(role='real_model_assisted_test', training_allowed=False)))
        (self.data / 'annotations.jsonl').write_bytes(b'')
        self.rows = []; self.publish_manifest()
        self.run = Path(self.tmp.name) / 'run'
        self.calls = []

    def publish_manifest(self):
        (self.data / 'manifest.json').write_text(json.dumps(self.rows, ensure_ascii=False))

    def add_row(self, mode='black'):
        payload = ('isolated-fixture-' + str(len(self.rows))).encode()
        ident = hashlib.sha256(payload).hexdigest()
        (self.data / 'images' / (ident + '.png')).write_bytes(payload)
        prompt = {'all': '请输入验证码文字', 'black': '请输入黑色文字', 'red': '请输入红色文字'}[mode]
        row = dict(id=ident, image='images/' + ident + '.png', split='test', source_prompt=prompt, requested_modes=[mode])
        self.rows.append(row); self.publish_manifest(); return row

    def fake_predict(self, path, mode, prompt):
        self.calls.append((path.name, mode, prompt))
        return dict(full_text='AB', full_colors=['black', 'red'], answer='Z', selected_view='masked', status='suggested',
            full_characters=[dict(text='A', confidence=.95), dict(text='B', confidence=.95)],
            evidence=dict(full=dict(raw_text='AB', confidence=.95), masked=dict(text='Z', confidence=.9), localized_answer='A'))

    def args(self, **kw):
        return SimpleNamespace(data=self.data, output=self.run, device='cpu', watch=False, interval=0.01,
            max_rows=500, model=Path('/unused/model'), checkpoint=None, pipeline_config=Path('/unused/pipeline'), **kw)

    def active(self):
        return [json.loads(line) for line in (self.data / 'proposals.jsonl').read_text().splitlines()]

    def test_wrong_checkpoint_pipeline_pair_is_rejected_before_prediction(self):
        guard = getattr(worker, 'validate_checkpoint_binding', None)
        self.assertTrue(callable(guard), 'pipeline/checkpoint binding guard is missing')
        guard({'checkpoint_sha256': 'a' * 64}, 'a' * 64)
        for pipeline, actual in (({'checkpoint_sha256': 'a' * 64}, 'b' * 64),
                                 ({'checkpoint_sha256': 'a' * 64}, None), ({}, 'b' * 64)):
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                guard(pipeline, actual)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch runtime environment only')
    def test_runtime_rejects_wrong_verified_checkpoint_before_loading_model(self):
        model = Path(self.tmp.name) / 'model'; model.mkdir()
        checkpoint = Path(self.tmp.name) / 'weights-only.pt'
        checkpoint.write_bytes(b'isolated tiny wrong-pair fixture; never deserialized')
        actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        Path(str(checkpoint) + '.sha256').write_text(actual + '  weights-only.pt\n')
        pipeline = Path(self.tmp.name) / 'pipeline.json'
        pipeline.write_text(json.dumps({'checkpoint_sha256': '0' * 64}))
        args = self.args(); args.model = model; args.checkpoint = checkpoint; args.pipeline_config = pipeline
        with self.assertRaisesRegex(ValueError, 'pipeline/checkpoint SHA256 mismatch'):
            worker.load_runtime(args)

    def test_runtime_closure_change_is_detected(self):
        hashes = getattr(worker, 'proposal_runtime_source_hashes', None)
        guard = getattr(worker, 'assert_runtime_sources', None)
        self.assertTrue(callable(hashes) and callable(guard), 'runtime source guard is missing')
        expected = hashes(); guard(expected)
        changed = dict(expected, **{'generate_full_data_proposals.py': '0' * 64})
        with self.assertRaisesRegex(ValueError, 'runtime source'):
            guard(changed)

    def test_manifest_identity_mode_policy_and_append_guards(self):
        self.add_row(); previous = worker.validate_snapshot(self.data)
        self.add_row('all'); self.assertEqual(len(worker.validate_snapshot(self.data, previous)), 2)
        original = copy.deepcopy(self.rows)
        for changed in ([original[1], original[0]], [], [dict(original[0], source_prompt='请输入红色文字'), original[1]],
                        [dict(original[0], split='train')], [dict(original[0], requested_modes=['all'])],
                        [original[0], original[0]], [dict(original[0], image='../outside.png')]):
            self.rows = changed; self.publish_manifest()
            with self.assertRaises(ValueError): worker.validate_snapshot(self.data, previous)
        self.rows = original; self.publish_manifest()
        (self.data / self.rows[0]['image']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'identity'): worker.validate_snapshot(self.data)
        (self.data / 'policy.json').write_text(json.dumps(dict(role='real_model_assisted_test', training_allowed=True)))
        with self.assertRaisesRegex(ValueError, 'policy'): worker.validate_snapshot(self.data)

    def test_one_shot_preserves_humans_and_keeps_masked_answer_separate(self):
        first = self.add_row(); second = self.add_row('red')
        history = json.dumps(dict(id=first['id'], text='HUMAN', status='unreadable')).encode() + b'\n'
        (self.data / 'annotations.jsonl').write_bytes(history)
        report = worker.run(self.args(), predictor=self.fake_predict, source={'checkpoint_sha256': 'test-lineage'})
        records = self.active(); self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['id'], second['id']); self.assertEqual(records[0]['answer'], 'B')
        self.assertEqual(records[0]['pipeline_answer'], 'Z'); self.assertEqual(records[0]['status'], 'suggested')
        self.assertEqual(records[0]['checkpoint_sha256'], 'test-lineage')
        self.assertEqual(self.calls, [(Path(second['image']).name, 'red', '请输入红色文字')])
        self.assertEqual((self.data / 'annotations.jsonl').read_bytes(), history)
        self.assertEqual(report['predicted'], 1)
        self.assertEqual(len((self.run / 'predictions.jsonl').read_text().splitlines()), 1)

    def test_human_save_during_inference_is_retained_and_excluded_at_publication(self):
        row = self.add_row()
        history = json.dumps(dict(id=row['id'], text='HUMAN', status='reviewed')).encode() + b'\n'
        def predict(path, mode, prompt):
            result = self.fake_predict(path, mode, prompt)
            (self.data / 'annotations.jsonl').write_bytes(history); return result
        worker.run(self.args(), predictor=predict, source={})
        self.assertEqual(self.active(), [])
        self.assertEqual((self.data / 'annotations.jsonl').read_bytes(), history)
        retained = json.loads((self.run / 'predictions.jsonl').read_text())
        self.assertEqual(retained['status'], 'suggested')

    def test_watch_waits_for_empty_queue_then_appends_and_stops_when_collector_terminal(self):
        args = self.args(); args.watch = True
        def wake(_):
            self.add_row('all')
            (self.data / 'exit-code.txt').write_text('0\n')
            (self.data / 'summary.json').write_text('{"complete": true}')
        report = worker.run(args, predictor=self.fake_predict, source={}, sleep=wake)
        self.assertEqual(report['stop_reason'], 'collector_terminal')
        self.assertEqual(len(self.calls), 1); self.assertEqual(self.calls[0][1], 'all')
        self.assertEqual(len(self.active()), 1)

    def test_watch_retains_each_prior_version_and_processes_each_row_once(self):
        self.add_row(); args = self.args(); args.watch = True
        def wake(_):
            self.add_row('red')
            (self.data / 'exit-code.txt').write_text('0\n'); (self.data / 'summary.json').write_text('{}')
        worker.run(args, predictor=self.fake_predict, source={}, sleep=wake)
        self.assertEqual(len(self.calls), 2); self.assertEqual(len(self.active()), 2)
        backups = sorted((self.run / 'activations').glob('*/previous-proposals.jsonl'))
        self.assertEqual(len(backups), 2)
        self.assertEqual(backups[0].read_bytes(), b'')
        self.assertEqual(len(backups[1].read_text().splitlines()), 1)

    def test_max_rows_bounds_one_shot_and_watch(self):
        self.add_row(); self.add_row(); args = self.args(); args.max_rows = 1; args.watch = True
        report = worker.run(args, predictor=self.fake_predict, source={}, sleep=lambda _: self.fail('must not wait'))
        self.assertEqual(report['stop_reason'], 'max_rows'); self.assertEqual(len(self.active()), 1)

    def test_external_writer_is_not_silently_overwritten(self):
        self.add_row(); external = b'{"id":"external","status":"suggested"}\n'
        def predict(path, mode, prompt):
            result = self.fake_predict(path, mode, prompt)
            (self.data / 'proposals.jsonl').write_bytes(external); return result
        with self.assertRaisesRegex(ValueError, 'external writer'):
            worker.run(self.args(), predictor=predict, source={})
        self.assertEqual((self.data / 'proposals.jsonl').read_bytes(), external)
        self.assertEqual((self.data / 'annotations.jsonl').read_bytes(), b'')
        self.assertTrue((self.run / 'predictions.jsonl').is_file())

    def test_publication_rechecks_human_history_during_staging(self):
        row = self.add_row(); self.run.mkdir()
        record = dict(id=row['id'], text='AB', colors=['black','red'], target_color='black', answer='A', status='suggested')
        history = json.dumps(dict(id=row['id'], status='reviewed', text='HUMAN')).encode() + b'\n'
        real_fsync = worker.os.fsync; saved = False
        def save_during_sync(fd):
            nonlocal saved
            real_fsync(fd)
            if not saved:
                saved = True; (self.data / 'annotations.jsonl').write_bytes(history)
        with patch.object(worker.os, 'fsync', side_effect=save_during_sync):
            result = worker.publish(self.data, self.run, self.rows, [record], b'', b'')
        self.assertEqual(self.active(), []); self.assertEqual(result['active'], b'')
        self.assertEqual((self.data / 'annotations.jsonl').read_bytes(), history)

    def test_publication_rejects_removal_of_a_review_observed_during_staging(self):
        row = self.add_row(); self.run.mkdir()
        record = dict(id=row['id'], text='AB', colors=['black','red'], target_color='black', answer='A', status='suggested')
        history = json.dumps(dict(id=row['id'], status='reviewed', text='HUMAN')).encode() + b'\n'
        real_fsync = worker.os.fsync; calls = 0
        def change_history(fd):
            nonlocal calls
            real_fsync(fd); calls += 1
            if calls == 1: (self.data / 'annotations.jsonl').write_bytes(history)
            if calls == 5: (self.data / 'annotations.jsonl').write_bytes(b'')
        with patch.object(worker.os, 'fsync', side_effect=change_history):
            with self.assertRaisesRegex(ValueError, 'human history'):
                worker.publish(self.data, self.run, self.rows, [record], b'', b'')
        self.assertFalse((self.data / 'proposals.jsonl').exists())

    def test_terminal_marker_race_still_processes_final_manifest_append(self):
        self.add_row(); args = self.args(); args.watch = True
        def terminal(_):
            if len(self.rows) == 1: self.add_row('red')
            return True
        with patch.object(worker, 'collector_terminal', side_effect=terminal):
            report = worker.run(args, predictor=self.fake_predict, source={}, sleep=lambda _: self.fail('must not wait'))
        self.assertEqual(report['predicted'], 2)
        self.assertEqual(len(self.active()), 2)

    def test_cli_existing_run_is_untouched_after_failure(self):
        self.run.mkdir(); (self.run / 'keep.txt').write_text('preserve')
        command = [sys.executable, str(Path(worker.__file__)), '--data', str(self.data),
            '--model', '/unused/model', '--pipeline-config', '/unused/pipeline', '--output', str(self.run)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sorted(p.name for p in self.run.iterdir()), ['keep.txt'])

    def test_history_rewrite_rejected_without_overwriting_active(self):
        self.add_row(); original = b'{"id":"old","status":"reviewed"}\n'
        (self.data / 'annotations.jsonl').write_bytes(original)
        def predict(path, mode, prompt):
            result = self.fake_predict(path, mode, prompt)
            (self.data / 'annotations.jsonl').write_bytes(b''); return result
        with self.assertRaisesRegex(ValueError, 'human history'):
            worker.run(self.args(), predictor=predict, source={})
        self.assertFalse((self.data / 'proposals.jsonl').exists())


if __name__ == '__main__': unittest.main()
