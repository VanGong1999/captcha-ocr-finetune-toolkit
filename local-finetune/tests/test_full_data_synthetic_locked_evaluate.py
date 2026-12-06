"""CPU integrity tests only: no trained model, OCR inference, or stress-set scoring."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class SyntheticLockedTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('full_data_synthetic_locked_evaluate'), 'locked synthetic evaluator missing')
        self.api = __import__('full_data_synthetic_locked_evaluate')

    def fixture(self, root):
        data = root/'synthetic'; data.mkdir(); (data/'images').mkdir()
        rows = []
        for index, (text, colors, target, answer) in enumerate([
                ('中A', ['black','black'], 'all', '中A'),
                ('B文', ['red','blue'], 'red', 'B'),
                ('C', ['black'], 'red', '')]):
            image = Image.new('RGB', (120,50), (20+index,30,40))
            identity = hashlib.sha256(image.tobytes()).hexdigest()
            relative = 'images/'+identity+'.png'; image.save(data/relative)
            rows.append(dict(id=identity,image=relative,split='test',status='synthesized',truth_status='synthesized',
                             data_role='synthetic_stress_test',text=text,colors=colors,
                             target_color=target,requested_modes=[target],answer=answer,
                             mode={'all':'ALL','red':'R'}[target],stratum='black4' if index==0 else 'colored'))
        (data/'manifest.json').write_text(json.dumps(rows))
        for name in ('design-policy.json','schema-correction-policy.json'):
            (data/name).write_text('{}')
            Path(str(data/name)+'.sha256').write_text(hashlib.sha256(b'{}').hexdigest()+'  '+name+'\n')
        (data/'parent-provenance.json').write_text('{}'); (data/'README.md').write_text('fixture only')
        self.write_manifest(data,rows)
        return data, rows

    def write_manifest(self, data, rows):
        (data/'manifest.json').write_text(json.dumps(rows))
        provenance=dict(schema='supplemental-synthetic-test-canonical-v2',images=len(rows),
                        data_role='synthetic_stress_test',evaluation_performed=False,
                        manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest())
        (data/'provenance.json').write_text(json.dumps(provenance))

    def winner_lock(self, root, data):
        import full_data_final as final
        from test_full_data_final import FinalEvaluationTests
        from experiment_lock import seal_lock
        helper = FinalEvaluationTests(); variant, realdata, _, _ = helper.selection_fixture(root, final)
        payload=dict(purpose=final.PURPOSE, data=str(realdata), selection_policy=str(root/'policy.json'),
                     selected_variant='winner',variants=[variant])
        paths=final.required_inputs(payload)|self.api.required_synthetic_inputs(data)
        payload['input_files']=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(paths)]
        path=root/'lock.json'; seal_lock(path,payload)
        return path,payload

    def test_real_canonical_truth_pixel_id_and_entire_safe_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); data,rows=self.fixture(root)
            result=self.api.read_synthetic_rows(data)
            self.assertEqual([r['truth_answer'] for r in result], ['中A','B',''])
            required=self.api.required_synthetic_inputs(data)
            self.assertIn(Path(self.api.__file__).resolve(),required)
            self.assertTrue({p.resolve() for p in data.rglob('*') if p.is_file()}<=required)
            lock,payload=self.winner_lock(root,data)
            prepared=self.api.prepare_evaluation(lock,data)
            self.assertEqual(prepared['rows'],result)
            self.assertEqual(prepared['payload']['selected_variant'],'winner')
            for missing in (data/'manifest.json',data/rows[0]['image'],Path(self.api.__file__).resolve()):
                partial={**payload,'input_files':[entry for entry in payload['input_files'] if Path(entry['path'])!=missing]}
                with self.subTest(missing=missing),self.assertRaisesRegex(ValueError,'unlocked'):
                    self.api.validate_synthetic_inputs(partial,data)

    def test_synthesized_test_truth_unique_ids_and_pixel_identity_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,rows=self.fixture(Path(tmp).resolve())
            for changed in (dict(rows[0],split='train'),dict(rows[0],status='reviewed'),
                            dict(rows[0],truth_status='reviewed'),dict(rows[0],data_role='training'),
                            dict(rows[0],answer='wrong'),dict(rows[0],requested_modes=['ALL']),
                            dict(rows[0],id=hashlib.sha256((data/rows[0]['image']).read_bytes()).hexdigest())):
                self.write_manifest(data,[changed,*rows[1:]])
                with self.subTest(changed=changed),self.assertRaises(ValueError): self.api.read_synthetic_rows(data)
            self.write_manifest(data,[rows[0],rows[0]])
            with self.assertRaises(ValueError): self.api.read_synthetic_rows(data)

    def test_unsafe_paths_and_symlinks_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();data,rows=self.fixture(root)
            for path in ('../outside.png',str((data/rows[0]['image']).resolve())):
                self.write_manifest(data,[dict(rows[0],image=path)])
                with self.assertRaises(ValueError):self.api.read_synthetic_rows(data)
            self.write_manifest(data,rows)
            link=data/'link.png';link.symlink_to(data/rows[0]['image'])
            with self.assertRaises(ValueError):self.api.required_synthetic_inputs(data)
            link.unlink();link.symlink_to(data/'images',target_is_directory=True)
            with self.assertRaises(ValueError):self.api.required_synthetic_inputs(data)
            link.unlink();(root/'alias').symlink_to(data,target_is_directory=True)
            with self.assertRaises(ValueError):self.api.required_synthetic_inputs(root/'alias')

    def test_locked_pixel_or_source_mutation_fails_without_loading_model(self):
        from experiment_lock import seal_lock,load_lock
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();data,rows=self.fixture(root)
            source=root/'source.py';source.write_text('frozen source')
            paths=self.api.required_synthetic_inputs(data,source_path=source)
            payload=dict(selected_variant='one',variants=[dict(id='one')],input_files=[
                dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(paths)])
            lock=root/'minimal-lock.json';seal_lock(lock,payload);load_lock(lock)
            source.write_text('changed source')
            with self.assertRaises(ValueError):load_lock(lock)
            source.write_text('frozen source'); Image.new('RGB',(120,50),'white').save(data/rows[0]['image'])
            with self.assertRaises(ValueError):load_lock(lock)
            with self.assertRaises(ValueError):self.api.read_synthetic_rows(data)

    def test_unlocked_new_file_rejected_before_model_initialization_and_output_reuse_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();data,_=self.fixture(root);lock,_=self.winner_lock(root,data)
            (data/'added.txt').write_text('unlocked')
            with patch.object(self.api,'load_selected_model',side_effect=AssertionError('model initialization attempted')):
                with self.assertRaisesRegex(ValueError,'unlocked'):
                    self.api.evaluate(SimpleNamespace(lock=lock,data=data,out=root/'out',device='cpu'))
            self.assertFalse((root/'out').exists())
            (root/'existing').mkdir()
            with self.assertRaises(FileExistsError):
                self.api.evaluate(SimpleNamespace(lock=lock,data=data,out=root/'existing',device='cpu'))

    def test_reports_cannot_be_created_inside_frozen_datasets_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();data,_=self.fixture(root);lock,payload=self.winner_lock(root,data)
            for forbidden in (data/'report', Path(payload['data'])/'report', Path(payload['variants'][0]['model'])/'report'):
                with patch.object(self.api,'load_selected_model',side_effect=AssertionError('model initialization attempted')):
                    with self.assertRaises(ValueError):
                        self.api.evaluate(SimpleNamespace(lock=lock,data=data,out=forbidden,device='cpu'))
                self.assertFalse(forbidden.exists())

    def test_after_check_rejects_new_unlocked_bytes_and_even_resealed_lock_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();data,_=self.fixture(root);lock,_=self.winner_lock(root,data)
            prepared=self.api.prepare_evaluation(lock,data)
            self.api.verify_unchanged(prepared,lock,data)
            extra=data/'new.txt';extra.write_text('unlocked after start')
            with self.assertRaises(ValueError): self.api.verify_unchanged(prepared,lock,data)
            extra.unlink()
            payload=json.loads(lock.read_text());payload['new_note']='different valid lock'
            lock.write_text(json.dumps(payload))
            Path(str(lock)+'.sha256').write_text(hashlib.sha256(lock.read_bytes()).hexdigest()+'  '+lock.name+'\n')
            with self.assertRaises(ValueError): self.api.verify_unchanged(prepared,lock,data)

    def test_error_empty_and_empty_truth_stay_in_every_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,_=self.fixture(Path(tmp).resolve());rows=self.api.read_synthetic_rows(data)
            predictions=[dict(id=r['id'],full_text='',answer='',status='error') for r in rows]
            predictions[-1]['status']='suggested'
            metrics=self.api.synthetic_metrics(rows,predictions)
            self.assertEqual(metrics['all_test']['n'],3)
            self.assertEqual(metrics['all_test']['accepted_exact'],0)
            self.assertEqual(metrics['all_test']['accepted_accuracy'],0)
            self.assertEqual(metrics['all_test']['empty_truth_count'],1)
            self.assertEqual(sum(m['n'] for m in metrics['by_mode'].values()),3)
            self.assertEqual(sum(m['n'] for m in metrics['by_stratum'].values()),3)
            self.assertEqual(metrics['by_stratum']['colored']['n'],2)
            self.assertGreater(metrics['all_test']['accepted_accuracy_wilson95'][1],0)


if __name__=='__main__':unittest.main()
