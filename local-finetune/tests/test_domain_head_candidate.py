"""Catch reordered/held-out class selection, corrupt checkpoints and wrong slicing."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    torch = None

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


class DomainHeadTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.find_spec('domain_head_candidate')
        self.assertIsNotNone(spec, 'domain head candidate implementation missing')
        self.module = __import__('domain_head_candidate')

    def fixture(self, root):
        data = root / 'data'; data.mkdir()
        (data / 'frozen-manifest.json').write_text(json.dumps([
            {'id': str(i), 'split': split, 'image': 'never-open.png'}
            for i, split in enumerate(['train', 'val', 'test'])]))
        (data / 'annotations-snapshot.jsonl').write_text('\n'.join(json.dumps(
            {'id': str(i), 'status': 'reviewed', 'text': text})
            for i, text in enumerate(['甲A', '乙', '丙'])))
        vocab = root / 'vocab.txt'; vocab.write_text('丁\n')
        return data, vocab

    def test_blank_stable_order_ascii_and_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, vocab = self.fixture(Path(tmp))
            chars = ['blank', '乙', 'A', '丙', '甲', '丁', 'a', '1']
            result = self.module.select_classes(chars, data, vocab)
            self.assertEqual(result['keep_indices'], [0, 2, 4, 5, 6, 7])
            self.assertEqual(result['train_records'], 1)
            first_hash = result['train_label_text_sha256']
            labels = data / 'annotations-snapshot.jsonl'
            labels.write_text(labels.read_text().replace('乙', '己').replace('丙', '庚'))
            second = self.module.select_classes(chars, data, vocab)
            self.assertEqual(second['keep_indices'], result['keep_indices'])
            self.assertEqual(second['train_label_text_sha256'], first_hash)

    def test_duplicate_or_malformed_characters_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, vocab = self.fixture(Path(tmp))
            for chars in ([], ['blank', 'A', 'A'], ['blank', 12], ['blank', '']):
                with self.subTest(chars=chars), self.assertRaises(ValueError):
                    self.module.select_classes(chars, data, vocab)

    def test_official_multicodepoint_tokens_allowed_but_not_selected_as_characters(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, vocab = self.fixture(Path(tmp))
            result = self.module.select_classes(['blank', '甲', 'A', '丁', '🇨🇳'], data, vocab)
            self.assertEqual(result['keep_indices'], [0, 1, 2, 3])

    def test_unknown_training_character_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, vocab = self.fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'TRAIN'):
                self.module.select_classes(['blank', 'A', '丁'], data, vocab)

    @unittest.skipIf(torch is None, 'CPU PyTorch environment required')
    def test_slice_exact_logits_dtype_device_bias_and_original_unchanged(self):
        for bias in (False, True):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(bias=bias, dtype=dtype):
                    source = torch.nn.Linear(3, 5, bias=bias, dtype=dtype)
                    with torch.no_grad():
                        source.weight.copy_(torch.arange(15).reshape(5, 3))
                        if bias: source.bias.copy_(torch.arange(5))
                    source.eval(); source.weight.requires_grad_(False)
                    before = source.weight.detach().clone()
                    sliced = self.module.slice_linear(source, [0, 2, 4])
                    x = torch.tensor([[1., 2., 3.], [-2., 0., 1.]], dtype=dtype)
                    self.assertTrue(torch.equal(sliced(x), source(x)[:, [0, 2, 4]]))
                    self.assertTrue(torch.equal(source.weight, before))
                    self.assertEqual(sliced.weight.dtype, dtype)
                    self.assertEqual(sliced.weight.device, source.weight.device)
                    self.assertEqual(sliced.weight.requires_grad, False)
                    self.assertEqual(sliced.training, False)
                    self.assertEqual(sliced.bias is None, not bias)
                    for invalid in ([2, 0], [0, 0], [0, 5], []):
                        with self.assertRaises(ValueError): self.module.slice_linear(source, invalid)

    @unittest.skipIf(torch is None, 'CPU PyTorch environment required')
    def test_checkpoint_requires_checksum_and_complete_character_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.pt'
            model = torch.nn.Linear(2, 2)
            torch.save({'schema': 2, 'contract': {'characters': ['blank', 'A']},
                        'model': model.state_dict(), 'epoch': 0}, path)
            with self.assertRaisesRegex(ValueError, 'sidecar'):
                self.module.load_checkpoint(path, model, ['blank', 'A'])
            sidecar = Path(str(path) + '.sha256')
            sidecar.write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '  weights.pt\n')
            with self.assertRaisesRegex(ValueError, 'vocabulary'):
                self.module.load_checkpoint(path, model, ['blank', 'B'])
            result = self.module.load_checkpoint(path, model, ['blank', 'A'])
            self.assertEqual(result['parent_epoch'], 0)
            path.write_bytes(path.read_bytes() + b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                self.module.load_checkpoint(path, model, ['blank', 'A'])


if __name__ == '__main__': unittest.main()
