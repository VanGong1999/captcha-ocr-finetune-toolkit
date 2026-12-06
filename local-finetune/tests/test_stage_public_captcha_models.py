"""Archive regressions: privacy projection, tensor preservation and integrity refusal."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
try:
    import torch
    from safetensors.torch import load_file
except ModuleNotFoundError:
    torch = None
    load_file = None

SCRIPT = Path(__file__).parents[1] / 'scripts/stage_public_captcha_models.py'

class PublicModelArchiveTests(unittest.TestCase):
    def api(self):
        self.assertTrue(SCRIPT.is_file(), 'model staging implementation is missing')
        spec = importlib.util.spec_from_file_location('stage_public_captcha_models', SCRIPT)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        return mod

    def test_projection_removes_absolute_paths_secrets_and_business_fields(self):
        m = self.api()
        value = {'learning_rate': 1e-4, '_name_or_path': '/path/to/user/model',
                 'nested': {'note': '/Volumes/private/run', 'token': 'PRIVATE', 'fpdm': '001'},
                 'url': 'https://example.org/base', 'model_type': 'ocr'}
        projected = m.sanitize_config(value)
        self.assertEqual(projected, {'learning_rate': 1e-4, 'nested': {},
                                     'url': 'https://example.org/base', 'model_type': 'ocr'})

    @unittest.skipIf(torch is None, 'Torch+safetensors environment required; run .venv-mps-full-data/bin/python')
    def test_torch_conversion_keeps_every_tensor_and_no_private_pickle_metadata(self):
        m = self.api()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'epoch.pt'
            state = {'model.weight': torch.arange(12).reshape(3, 4).float(),
                     'counter': torch.tensor(2, dtype=torch.int64)}
            torch.save({'model': state, 'epoch': 7, 'config': {'run': '/Users/private', 'lr': 1e-4},
                        'rng': {'private': '/Users/private'}, 'optimizer': {'private': 'SECRET'}}, source)
            result = m.convert_torch(source, root / 'public.safetensors', m.sha256(source))
            self.assertEqual(result['tensor_count'], 2)
            self.assertTrue(result['tensor_identity_verified'])
            for name, tensor in load_file(root / 'public.safetensors').items():
                self.assertTrue(torch.equal(tensor, state[name]))
            serialized = json.dumps(result)
            self.assertNotIn('/Users/', serialized); self.assertNotIn('SECRET', serialized)
            self.assertEqual(result['epoch'], 7)

    @unittest.skipIf(torch is None, 'Torch+safetensors environment required; run .venv-mps-full-data/bin/python')
    def test_wrong_source_hash_refuses_conversion_and_writes_no_public_weight(self):
        m = self.api()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'epoch.pt'; target = root / 'public.safetensors'
            source.write_bytes(b'not a checkpoint')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                m.convert_torch(source, target, '0' * 64)
            self.assertFalse(target.exists())

    def test_materializer_rebuilds_selected_version_and_rejects_corruption(self):
        m = self.api()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); blob = root / 'blobs/weight'; blob.parent.mkdir(); blob.write_bytes(b'weights')
            version = root / 'versions/demo'; version.mkdir(parents=True)
            (version / 'artifacts.json').write_text(json.dumps({'artifacts': [{'public_path': 'blobs/weight',
                'restore_path': 'model.safetensors', 'sha256': m.sha256(blob)}]}))
            m.materialize(root, 'demo', root / 'restored')
            self.assertEqual((root / 'restored/model.safetensors').read_bytes(), b'weights')
            (root / 'restored/model.safetensors').write_bytes(b'user-edited-restore')
            self.assertEqual(blob.read_bytes(), b'weights', 'restoration must not mutate archive/source hardlinks')
            blob.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                m.materialize(root, 'demo', root / 'other')

    def test_enrichment_retains_safe_yaml_plan_and_architecture_without_local_paths(self):
        m = self.api()
        self.assertTrue(hasattr(m, 'enrich'), 'YAML/config-only and architecture enrichment is missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'private'; source.mkdir()
            (source/'config.yml').write_text('Architecture:\n  name: OCR\nGlobal:\n  save_model_dir: /Users/private\n  epoch_num: 2\n')
            inventory=root/'inventory.json'; inventory.write_text(json.dumps({'runs':[{'id':'plan','source':str(source),'weight_files':[]}], 'model_assets':[]}))
            archive=root/'archive'; v=archive/'versions/run--plan';v.mkdir(parents=True)
            (v/'artifacts.json').write_text(json.dumps({'id':'run--plan','artifacts':[]}))
            m.enrich(inventory,archive)
            value=(v/'config/config.yml').read_text()
            self.assertIn('OCR',value);self.assertIn('epoch_num',value)
            self.assertNotIn('/Users/',value)

    def test_static_graph_is_byte_exact_not_configuration_projected(self):
        m=self.api()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'private';source.mkdir()
            graph=b'{"source":"operator", "program": [1,2,3]}\n'
            (source/'inference.json').write_bytes(graph)
            inventory=root/'inventory.json';inventory.write_text(json.dumps({'runs':[], 'model_assets':[{'id':'static','source':str(source),'weight_files':[]}]}))
            archive=root/'archive';v=archive/'versions/asset--static';v.mkdir(parents=True)
            (v/'artifacts.json').write_text(json.dumps({'artifacts':[]}))
            m.enrich(inventory,archive)
            target=v/'config/inference.json'
            self.assertTrue(target.exists(),'exact static graph sidecar is missing')
            self.assertEqual(target.read_bytes(),graph)

if __name__ == '__main__': unittest.main()
