"""CPU regressions for the MPS checkpoint contract; never starts a GPU task."""
import copy
import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import mps_resume as resume
except ImportError:
    resume = None


class IdentityTests(unittest.TestCase):
    def test_actual_record_labels_metadata_order_and_pixels_are_bound(self):
        self.assertIsNotNone(resume, 'MPS actual-record identity and resume helper missing')
        import cv2
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            cv2.imwrite(str(data / 'a.png'), np.zeros((3, 4, 3), np.uint8))
            cv2.imwrite(str(data / 'b.png'), np.ones((3, 4, 3), np.uint8))
            records = {'train': [dict(id='a', image='a.png', text='A', split='train', answer='A'),
                                 dict(id='b', image='b.png', text='B', split='train', answer='B')],
                       'val': [dict(id='v', image='b.png', text='B', split='val')]}
            original = resume.actual_data_identity(data, records, ['blank', 'A', 'B'])
            for field, value in [('text', 'B'), ('answer', ''), ('split', 'test')]:
                altered = copy.deepcopy(records)
                altered['train'][0][field] = value
                self.assertNotEqual(original, resume.actual_data_identity(data, altered, ['blank', 'A', 'B']))
            altered = copy.deepcopy(records)
            altered['train'].reverse()
            self.assertNotEqual(original, resume.actual_data_identity(data, altered, ['blank', 'A', 'B']))
            self.assertNotEqual(original, resume.actual_data_identity(data, records, ['blank', 'B', 'A']))
            cv2.imwrite(str(data / 'a.png'), np.full((3, 4, 3), 70, np.uint8))
            self.assertNotEqual(original, resume.actual_data_identity(data, records, ['blank', 'A', 'B']))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires the isolated PyTorch environment')
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(resume, 'MPS actual-record identity and resume helper missing')
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        torch.manual_seed(12)
        np.random.seed(13)
        random.seed(14)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.3), torch.nn.Linear(3, 1))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.01)
        self.config = dict(batch=2, channel_order='bgr', lr=.01, epochs=5, patience=3,
                           seed=12, loss='CTC', freeze_bn_statistics=True, device='cpu')
        self.characters = ['blank', 'A']
        self.identity = {'actual_records_sha256': 'frozen'}
        self.contract = resume.training_contract(self.config, self.model, self.characters, {'train.py': 'sourcehash'})
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def step(self, model, optimizer):
        # All three CPU RNGs influence a real Adam update.
        inputs = self.torch.tensor(np.random.normal(size=(2, 3)), dtype=self.torch.float32)
        target = self.torch.full((2, 1), random.random())
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = (model(inputs) - target).square().mean()
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    def save(self, path=None, **overrides):
        path = path or self.directory / 'epoch-002.pt'
        values = dict(epoch=2, best=(1, -.2), best_epoch=2, stale=0,
                      identity=self.identity, contract=self.contract, device='cpu',
                      config=self.config, metrics={'full': {'accepted_exact': 1}}, best_reference=None)
        values.update(overrides)
        resume.save_checkpoint(path, self.model, self.optimizer, **values)
        return path

    def assert_tree_equal(self, one, two):
        if isinstance(one, self.torch.Tensor):
            self.assertTrue(self.torch.equal(one, two))
        elif isinstance(one, dict):
            self.assertEqual(one.keys(), two.keys())
            for key in one:
                self.assert_tree_equal(one[key], two[key])
        elif isinstance(one, (list, tuple)):
            self.assertEqual(len(one), len(two))
            for a, b in zip(one, two):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(one, two)

    def test_new_model_and_adam_continue_the_identical_cpu_step(self):
        self.step(self.model, self.optimizer)
        checkpoint = self.save(stale=1)
        expected_loss = self.step(self.model, self.optimizer)
        expected_model = copy.deepcopy(self.model.state_dict())
        expected_adam = copy.deepcopy(self.optimizer.state_dict())
        other = copy.deepcopy(self.model)
        other_optimizer = self.torch.optim.AdamW(other.parameters(), lr=.01)
        state = resume.restore_checkpoint(checkpoint, other, other_optimizer,
                                          self.identity, self.contract, 'cpu')
        self.assertEqual(state['stale'], 1)
        actual_loss = self.step(other, other_optimizer)
        self.assertEqual(expected_loss, actual_loss)
        self.assert_tree_equal(expected_model, other.state_dict())
        self.assert_tree_equal(expected_adam, other_optimizer.state_dict())

    def test_rejects_changed_training_semantics_and_legacy_checkpoint(self):
        checkpoint = self.save()
        for field, value in [('batch', 1), ('channel_order', 'rgb'), ('lr', .1), ('epochs', 8), ('patience', 7)]:
            config = {**self.config, field: value}
            contract = resume.training_contract(config, self.model, self.characters, {'train.py': 'sourcehash'})
            with self.assertRaisesRegex(ValueError, 'contract'):
                resume.restore_checkpoint(checkpoint, self.model, self.optimizer, self.identity, contract, 'cpu')
        legacy = self.directory / 'legacy.pt'
        self.torch.save({'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict()}, legacy)
        resume.write_checksum(legacy)
        with self.assertRaisesRegex(ValueError, 'legacy|schema'):
            resume.restore_checkpoint(legacy, self.model, self.optimizer, self.identity, self.contract, 'cpu')

    def test_shape_dtype_optimizer_order_and_digest_are_checked_before_loading(self):
        checkpoint = self.save()
        double_model = copy.deepcopy(self.model).double()
        optimizer = self.torch.optim.AdamW(double_model.parameters(), lr=.01)
        with self.assertRaisesRegex(ValueError, 'dtype|layout'):
            resume.restore_checkpoint(checkpoint, double_model, optimizer, self.identity, self.contract, 'cpu')
        reversed_optimizer = self.torch.optim.AdamW(list(self.model.parameters())[::-1], lr=.01)
        with self.assertRaisesRegex(ValueError, 'parameter.*order|parameter.*name'):
            resume.restore_checkpoint(checkpoint, self.model, reversed_optimizer, self.identity, self.contract, 'cpu')
        with checkpoint.open('ab') as stream:
            stream.write(b'corruption')
        with self.assertRaisesRegex(ValueError, 'SHA256|checksum'):
            resume.restore_checkpoint(checkpoint, self.model, self.optimizer, self.identity, self.contract, 'cpu')

    def test_early_stop_state_and_previous_best_survive_new_run(self):
        best = self.save(self.directory / 'epoch-001.pt', epoch=1, best_epoch=1)
        reference = resume.publish_best(self.directory, best, 1, {'full': {'accepted_exact': 1}})
        later = self.save(epoch=2, best_epoch=1, stale=2, best_reference=reference)
        new_run = self.directory / 'continued'
        new_run.mkdir()
        state = resume.restore_checkpoint(later, self.model, self.optimizer, self.identity, self.contract, 'cpu')
        inherited = resume.inherit_best(new_run, later, state)
        manifest = json.loads((new_run / 'best.json').read_text())
        self.assertEqual(state['stale'] + 1, self.config['patience'])
        self.assertEqual(manifest['epoch'], 1)
        self.assertTrue(Path(manifest['checkpoint']).is_file())
        self.assertEqual(inherited['sha256'], reference['sha256'])
        self.assertEqual(resume.verified_digest(Path(manifest['checkpoint'])), reference['sha256'])

    def test_baseline_is_a_retained_selection_candidate_and_never_overwritten(self):
        checkpoint = self.save(self.directory / 'epoch-000.pt', epoch=0, best_epoch=0,
                               best=(3, -.1), stale=0)
        reference = resume.publish_best(self.directory, checkpoint, 0, {'full': {'accepted_exact': 3}})
        self.assertEqual(reference['epoch'], 0)
        self.assertTrue((self.directory / reference['filename']).exists())
        with self.assertRaises(FileExistsError):
            self.save(checkpoint, epoch=0, best_epoch=0)

    def test_mps_rng_api_is_separate_and_cross_device_migration_is_disclosed(self):
        sentinel = self.torch.tensor([3, 1, 4], dtype=self.torch.uint8)
        # Device API is mocked solely because this suite is prohibited from using GPU.
        with patch.object(self.torch.mps, 'get_rng_state', return_value=sentinel):
            state = resume.capture_rng('mps')
        self.assertTrue(self.torch.equal(state['accelerator'], sentinel))
        with patch.object(self.torch.mps, 'set_rng_state') as setter:
            boundary = resume.restore_rng(state, 'mps', 12)
        setter.assert_called_once()
        self.assertFalse(boundary['device_migration'])
        with patch.object(self.torch.cuda, 'manual_seed_all') as seed:
            migrated = resume.restore_rng(state, 'cuda:0', 12)
        seed.assert_called_once_with(12)
        self.assertTrue(migrated['device_migration'])
        self.assertFalse(migrated['bitwise_equivalence_claim'])

    def test_cuda_rng_follows_the_model_when_device_index_changes(self):
        sentinel = self.torch.tensor([2, 7, 1], dtype=self.torch.uint8)
        with patch.object(self.torch.cuda, 'get_rng_state', return_value=sentinel):
            state = resume.capture_rng('cuda:1')
        self.assertIsInstance(state['accelerator'], self.torch.Tensor,
                              'checkpoint must bind the RNG to the selected CUDA device')
        self.assertTrue(self.torch.equal(state['accelerator'], sentinel))
        with patch.object(self.torch.cuda, 'set_rng_state') as setter:
            boundary = resume.restore_rng(state, 'cuda:0', 12)
        self.assertTrue(self.torch.equal(setter.call_args.args[0], sentinel))
        self.assertEqual(str(setter.call_args.args[1]), 'cuda:0')
        self.assertTrue(boundary['device_migration'])

    def test_invalid_rng_is_rejected_before_model_parameters_are_mutated(self):
        checkpoint = self.save()
        state = self.torch.load(checkpoint, map_location='cpu', weights_only=False)
        state['rng'].pop('python')
        self.torch.save(state, checkpoint)
        Path(str(checkpoint)+'.sha256').unlink()
        resume.write_checksum(checkpoint)
        changed = copy.deepcopy(self.model)
        with self.torch.no_grad():
            next(changed.parameters()).add_(5)
        before = copy.deepcopy(changed.state_dict())
        optimizer = self.torch.optim.AdamW(changed.parameters(), lr=.01)
        with self.assertRaisesRegex(ValueError, 'RNG'):
            resume.restore_checkpoint(checkpoint, changed, optimizer, self.identity, self.contract, 'cpu')
        self.assert_tree_equal(before, changed.state_dict())

    def test_model_config_changes_with_identical_tensor_layout_are_rejected(self):
        from types import SimpleNamespace
        self.model.config = SimpleNamespace(to_dict=lambda: {'layer_norm_eps': 1e-5})
        self.contract = resume.training_contract(self.config, self.model, self.characters, {'train.py': 'sourcehash'})
        checkpoint = self.save()
        self.model.config = SimpleNamespace(to_dict=lambda: {'layer_norm_eps': .1})
        changed = resume.training_contract(self.config, self.model, self.characters, {'train.py': 'sourcehash'})
        with self.assertRaisesRegex(ValueError, 'contract'):
            resume.restore_checkpoint(checkpoint, self.model, self.optimizer, self.identity, changed, 'cpu')

    def test_contract_binds_the_loaded_opencv_runtime(self):
        import cv2
        self.assertIn('opencv_runtime', self.contract['versions'],
                      'headless OpenCV must not escape preprocessing-version validation')
        self.assertEqual(self.contract['versions']['opencv_runtime'], cv2.__version__)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires the isolated PyTorch environment')
class TrainerIntegrationTests(unittest.TestCase):
    def test_cli_keeps_baseline_and_interrupted_cpu_training_resumes_identically(self):
        import cv2
        import torch
        import mps_train
        self.assertTrue(callable(getattr(mps_train, 'main', None)),
                        'trainer has no testable main wired to the strict resume contract')

        class TinyCTC(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Module()
                self.head.head = torch.nn.Linear(3, 2)
                self.drop = torch.nn.Dropout(.3)
                self.register_buffer('steps', torch.tensor(0))

            def forward(self, inputs):
                if self.training:
                    self.steps.add_(1)
                features = self.drop(inputs.mean((2, 3))).unsqueeze(1).repeat(1, 4, 1)
                return self.head.head(features).softmax(-1)

        def loader(directory, device):
            self.assertEqual(device, 'cpu')
            return TinyCTC(), ['blank', 'A']

        def inference(model, characters, rows, data, *args, **kwargs):
            model.eval()
            exact = 1 if int(model.steps) == 0 else 0
            return [], dict(accepted_exact=exact, cer=0. if exact else 1., samples=1)

        class Interrupted(Exception):
            pass

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'data'
            data.mkdir()
            rows, annotations = [], []
            for split in ['train', 'val']:
                image = split + '.png'
                cv2.imwrite(str(data / image), np.full((4, 8, 3), 100, np.uint8))
                rows.append(dict(id=split, image=image, split=split))
                annotations.append(dict(id=split, status='reviewed', text='A', colors=['red'],
                                        answer='A', target_color='red'))
            (data / 'frozen-manifest.json').write_text(json.dumps(rows))
            (data / 'annotations-snapshot.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in annotations))
            args = ['--model', str(root / 'unused'), '--data', str(data), '--device', 'cpu',
                    '--epochs', '3', '--batch', '1', '--patience', '3']
            uninterrupted, interrupted, continued = [root / name for name in ['whole', 'partial', 'resumed']]
            with patch.object(mps_train, 'load_model', side_effect=loader), \
                    patch.object(mps_train, 'infer_rows', side_effect=inference), \
                    patch.object(mps_train, 'register_external_run'):
                mps_train.main(args + ['--run', str(uninterrupted)])
                original_save = resume.save_checkpoint

                def save_then_interrupt(path, *positional, **keywords):
                    original_save(path, *positional, **keywords)
                    if keywords['epoch'] == 1:
                        raise Interrupted()

                with patch.object(mps_train, 'save_checkpoint', side_effect=save_then_interrupt):
                    with self.assertRaises(Interrupted):
                        mps_train.main(args + ['--run', str(interrupted)])
                mps_train.main(args + ['--run', str(continued), '--resume', str(interrupted/'epoch-001.pt')])
            whole = torch.load(uninterrupted/'epoch-003.pt', map_location='cpu', weights_only=False)
            restored = torch.load(continued/'epoch-003.pt', map_location='cpu', weights_only=False)
            baseline_best = json.loads((uninterrupted/'best.json').read_text())
            self.assertIn('target', baseline_best['metrics'], 'baseline must be fully scorable by downstream reports')
            self.assertTrue((uninterrupted/'baseline-target-validation.jsonl').is_file())
            self.assertEqual(restored['stale'], 3)
            self.assertEqual(restored['best_epoch'], 0)
            self.assertTrue(all(torch.equal(whole['model'][key], restored['model'][key]) for key in whole['model']))
            self.assertEqual(whole['metrics']['mean_ctc_loss'], restored['metrics']['mean_ctc_loss'])
            manifest = json.loads((continued/'best.json').read_text())
            self.assertEqual(manifest['epoch'], 0)
            self.assertTrue(Path(manifest['checkpoint']).exists())
            self.assertTrue((continued/'source/scripts/mps_train.py').exists())
            self.assertTrue((continued/'resume-boundary.json').exists())


if __name__ == '__main__':
    unittest.main()
