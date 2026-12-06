"""Real temporary-file backup/verification regressions; no training or GPU work."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import asset_registry as registry
except ImportError:
    registry = None
import backup
import verify_artifacts
from run_registry import register_external_run


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(registry, 'immutable external asset registry missing')
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root / 'project'
        self.project.mkdir()

    def asset(self, name='model'):
        directory = self.root / 'ssd' / name
        directory.mkdir(parents=True)
        (directory / 'weights.bin').write_bytes(b'original weights')
        return directory

    def test_registration_is_immutable_and_modified_assets_fail_validation(self):
        directory = self.asset()
        record = registry.register_asset(self.project, directory, 'model')
        self.assertEqual(len(registry.discover_assets(self.project)), 1)
        registry.verify_registered_assets(self.project)
        (directory / 'weights.bin').write_bytes(b'changed')
        with self.assertRaisesRegex((ValueError, RuntimeError), 'changed|manifest|checksum'):
            registry.register_asset(self.project, directory, 'model')
        with self.assertRaisesRegex((ValueError, RuntimeError), 'changed|manifest|checksum'):
            registry.verify_registered_assets(self.project)
        marker = self.project / 'reports/external-assets' / (record['archive_name'] + '.json')
        self.assertEqual(json.loads(marker.read_text())['files'][0]['sha256'],
                         hashlib.sha256(b'original weights').hexdigest())

    def test_overlapping_roots_copy_once_and_restore_offline(self):
        directory = self.asset('outer')
        child = directory / 'nested'
        child.mkdir()
        (child / 'data.bin').write_bytes(b'data')
        registry.register_asset(self.project, directory, 'model')
        registry.register_asset(self.project, child, 'probe')
        pairs = backup.gather_project_files(self.project)
        sources = [source for source, target in pairs]
        destinations = [target for source, target in pairs]
        self.assertEqual(len(sources), len(set(sources)))
        self.assertEqual(len(destinations), len(set(destinations)))
        self.assertEqual(sources.count(child.resolve() / 'data.bin'), 1)
        locations = backup.asset_archive_locations(self.project, pairs)
        snapshot = self.root / 'snapshot'
        for source, relative in pairs:
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        restored = snapshot / 'local-finetune'
        index = restored / 'external-assets/archive-locations.json'
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(locations))
        directory.rename(self.root / 'offline')
        assets = registry.verify_registered_assets(restored)
        self.assertEqual(len(assets), 2)
        self.assertTrue(all(Path(asset['resolved_path']).is_relative_to(restored.resolve()) for asset in assets))

    def test_missing_registered_asset_and_symlink_escape_fail_explicitly(self):
        directory = self.asset()
        registry.register_asset(self.project, directory, 'model')
        directory.rename(self.root / 'offline')
        with self.assertRaisesRegex(RuntimeError, 'unavailable|missing'):
            registry.discover_assets(self.project)
        other = self.asset('evil')
        (other / 'escape').symlink_to(self.root / 'offline', target_is_directory=True)
        with self.assertRaisesRegex((ValueError, RuntimeError), 'symlink'):
            registry.register_asset(self.project, other, 'probe')

    def test_project_symlinks_cannot_be_copied_and_virtualenvs_are_excluded(self):
        directory = self.asset()
        (self.project / '.venv').mkdir()
        (self.project / '.venv/python').symlink_to(directory / 'weights.bin')
        self.assertFalse(any('.venv' in relative.parts for source, relative in backup.gather_project_files(self.project)))
        (self.project / 'leak').symlink_to(directory / 'weights.bin')
        with self.assertRaisesRegex((ValueError, RuntimeError), 'symlink'):
            backup.gather_project_files(self.project)

    def test_isolated_full_data_runtime_is_excluded_without_omitting_similarly_named_model(self):
        env=self.project/'.venv-mps-full-data';env.mkdir()
        (env/'python').symlink_to('/usr/bin/python3')
        model=self.project/'.venv-model-weights';model.mkdir();(model/'weights.bin').write_bytes(b'keep model')
        (self.project/'requirements-mps-full-data.txt').write_text('torch==2.15.0\n')
        try:
            pairs=backup.gather_project_files(self.project)
        except ValueError as exc:
            self.fail('Known isolated runtime must be excluded from model/data backup: '+str(exc))
        self.assertEqual({str(p.relative_to(self.project.resolve())) for p,_ in pairs},
                         {'.venv-model-weights/weights.bin','requirements-mps-full-data.txt'})

    def test_pt_pair_must_have_matching_checksum_and_no_orphan_sidecar(self):
        run = self.asset('run')
        register_external_run(self.project, run)
        checkpoint = run / 'epoch.pt'
        checkpoint.write_bytes(b'checkpoint')
        sidecar = run / 'epoch.pt.sha256'
        with self.assertRaisesRegex((ValueError, RuntimeError), 'sidecar|checksum|SHA256'):
            backup.checkpoint_groups(self.project)
        sidecar.write_text('0'*64 + '  epoch.pt\n')
        with self.assertRaisesRegex((ValueError, RuntimeError), 'checksum|SHA256'):
            backup.checkpoint_groups(self.project)
        sidecar.write_text(hashlib.sha256(checkpoint.read_bytes()).hexdigest() + '  epoch.pt\n')
        self.assertTrue(backup.checkpoint_groups(self.project))
        checkpoint.unlink()
        with self.assertRaisesRegex((ValueError, RuntimeError), 'missing|orphan'):
            backup.checkpoint_groups(self.project)

    def test_legacy_probe_sidecar_requires_its_existing_report_hash_and_never_overwrites(self):
        self.assertTrue(callable(getattr(registry, 'seal_probe_checkpoint', None)),
                        'legacy probe sidecars must be sealed against the existing report hash')
        directory = self.asset('probe')
        checkpoint = directory/'probe.pt'
        checkpoint.write_bytes(b'probe checkpoint')
        report = directory/'report.json'
        report.write_text(json.dumps(dict(checkpoint=str(checkpoint), sha256='0'*64)))
        with self.assertRaisesRegex(ValueError, 'SHA256|checksum'):
            registry.seal_probe_checkpoint(directory)
        self.assertFalse((directory/'probe.pt.sha256').exists())
        checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        report.write_text(json.dumps(dict(checkpoint=str(checkpoint), sha256=checksum)))
        registry.seal_probe_checkpoint(directory)
        self.assertEqual((directory/'probe.pt.sha256').read_text(), checksum+'  probe.pt\n')
        (directory/'probe.pt.sha256').write_text('bad pre-existing checksum')
        with self.assertRaisesRegex(ValueError, 'SHA256|checksum'):
            registry.seal_probe_checkpoint(directory)
        self.assertEqual((directory/'probe.pt.sha256').read_text(), 'bad pre-existing checksum')

    def test_paddle_checkpoint_triples_are_still_required(self):
        run = self.asset('paddle')
        register_external_run(self.project, run)
        (run / 'latest.states').write_bytes(b'state')
        (run / 'latest.pdparams').write_bytes(b'weights')
        with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
            backup.checkpoint_groups(self.project)
        (run / 'latest.pdopt').write_bytes(b'Adam')
        self.assertTrue(backup.checkpoint_groups(self.project))

    def test_failed_run_is_preserved_without_claiming_success_active_run_blocks(self):
        run = self.asset('failed')
        register_external_run(self.project, run)
        (run / 'invocation.json').write_text(json.dumps({'config_only': False}))
        with self.assertRaisesRegex(RuntimeError, 'active'):
            verify_artifacts.verify_experiments(self.project)
        (run / 'exit-code.txt').write_text('1\n')
        report = verify_artifacts.verify_experiments(self.project)
        self.assertFalse(report['runs'][0]['successful'])
        self.assertEqual(report['runs'][0]['exit_code'], 1)
        self.assertTrue(any(source == run.resolve() / 'weights.bin'
                            for source, relative in backup.gather_project_files(self.project)))

    def synthetic(self):
        data = self.asset('synthetic')
        (data / 'weights.bin').unlink()
        rows = []
        for index, split in enumerate(['train', 'val']):
            image = Image.new('RGB', (4, 3), (index * 60, 10, 20))
            pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            filename = split + '.png'
            image.save(data / filename)
            rows.append(dict(id=pixel_hash, image=filename, split=split, text='A', colors=['red'],
                             target_color='red', answer='A', truth_status='synthesized'))
            (data / (split + '.txt')).write_text(filename + '\tA\n')
        (data / 'manifest.json').write_text(json.dumps(rows))
        return data, rows

    def test_synthetic_pixel_hash_colors_and_duplicate_leakage_are_validated(self):
        data, rows = self.synthetic()
        self.assertEqual(verify_artifacts.verify_synthetic_dataset(data)['samples'], 2)
        rows[0]['colors'] = []
        (data / 'manifest.json').write_text(json.dumps(rows))
        with self.assertRaisesRegex((ValueError, RuntimeError), 'color'):
            verify_artifacts.verify_synthetic_dataset(data)
        rows[0]['colors'] = ['red']
        rows[1].update(id=rows[0]['id'], image=rows[0]['image'])
        (data / 'manifest.json').write_text(json.dumps(rows))
        with self.assertRaisesRegex((ValueError, RuntimeError), 'duplicate|leakage'):
            verify_artifacts.verify_synthetic_dataset(data)

    def test_hf_files_are_verified_against_source_report_after_offline_restore(self):
        model = self.asset('hf')
        reports = self.project / 'reports/accuracy-goal'
        reports.mkdir(parents=True)
        provenance = reports / 'hf-mobile-source.json'
        provenance.write_text(json.dumps(dict(local_dir=str(model), files={
            'weights.bin': hashlib.sha256(b'original weights').hexdigest()})))
        registry.register_asset(self.project, model, 'model', source_report='reports/accuracy-goal/hf-mobile-source.json')
        self.assertEqual(verify_artifacts.verify_hf_sources(self.project)['models'], 1)
        pairs = backup.gather_project_files(self.project)
        snapshot = self.root / 'hf-snapshot'
        for source, relative in pairs:
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        restored = snapshot / 'local-finetune'
        index = restored / 'external-assets/archive-locations.json'
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(backup.asset_archive_locations(self.project, pairs)))
        model.rename(self.root / 'offline-model')
        self.assertEqual(verify_artifacts.verify_hf_sources(restored)['models'], 1)
        archived = Path(registry.discover_assets(restored)[0]['resolved_path'])
        (archived / 'weights.bin').write_bytes(b'bad')
        with self.assertRaisesRegex((ValueError, RuntimeError), 'SHA256|checksum|changed'):
            verify_artifacts.verify_hf_sources(restored)

    def test_untrusted_archive_location_cannot_escape_project(self):
        model = self.asset()
        record = registry.register_asset(self.project, model, 'model')
        index = self.project / 'external-assets/archive-locations.json'
        index.parent.mkdir()
        index.write_text(json.dumps({record['archive_name']: '../ssd/model'}))
        with self.assertRaisesRegex(ValueError, 'unsafe|escape'):
            registry.discover_assets(self.project)

    def test_archive_index_is_authoritative_even_if_original_is_available(self):
        model = self.asset()
        record = registry.register_asset(self.project, model, 'model')
        index = self.project/'external-assets/archive-locations.json'
        index.parent.mkdir()
        index.write_text(json.dumps({record['archive_name']: 'external-assets/missing-copy'}))
        with self.assertRaisesRegex(RuntimeError, 'archive|missing|unavailable'):
            registry.discover_assets(self.project)

    def test_backup_cli_fixture_includes_assets_and_certifies_its_exact_manifest(self):
        scripts = self.project / 'scripts'
        scripts.mkdir()
        source_scripts = Path(backup.__file__).parent
        for name in ['backup.py', 'run_registry.py', 'asset_registry.py']:
            shutil.copy2(source_scripts / name, scripts / name)
        asset = self.asset()
        registry.register_asset(self.project, asset, 'model')
        run = self.asset('failed-run')
        (run / 'invocation.json').write_text(json.dumps({'config_only': False}))
        (run / 'exit-code.txt').write_text('1\n')
        register_external_run(self.project, run)
        destination = self.root / 'snapshots'
        completed = subprocess.run([sys.executable, '-B', str(scripts/'backup.py'), '--destination', str(destination)],
                                   text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads((self.project/'reports/latest-backup.json').read_text())
        snapshot = Path(report['destination'])
        manifest = json.loads((snapshot/'manifest.json').read_text())
        self.assertEqual(len(manifest), len({item['path'] for item in manifest}))
        self.assertEqual(report['bytes'], sum(item['size'] for item in manifest))
        for item in manifest:
            path = snapshot / item['path']
            self.assertEqual(item['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        restored = snapshot/'local-finetune'
        asset.rename(self.root/'offline')
        self.assertEqual(len(registry.verify_registered_assets(restored)), 1)
        (run/'exit-code.txt').unlink()
        blocked = subprocess.run([sys.executable, '-B', str(scripts/'backup.py'), '--destination', str(self.root/'blocked')],
                                 text=True, capture_output=True)
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn('active', blocked.stderr)
        self.assertFalse((self.root/'blocked').exists())


if __name__ == '__main__':
    unittest.main()
