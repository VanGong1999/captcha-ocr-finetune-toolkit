import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    from run_registry import register_external_run, discover_runs
    from backup import gather_project_files, require_quiescent_runs
except ImportError:
    register_external_run=discover_runs=gather_project_files=None


class ExternalBackupTests(unittest.TestCase):
    def test_portable_archive_can_rebind_unavailable_original_ssd_path(self):
        self.assertTrue(callable(register_external_run))
        with tempfile.TemporaryDirectory() as d:
            project=Path(d)/'project';project.mkdir();external=Path(d)/'ssd/run';external.mkdir(parents=True)
            register_external_run(project,external)
            marker=next((project/'reports/external-runs').glob('*.json'))
            key=json.loads(marker.read_text())['archive_name']
            archived=project/'external-runs'/key;archived.mkdir(parents=True)
            external.rmdir()
            self.assertIn(archived.resolve(),discover_runs(project))

    def test_registered_external_run_is_guarded_and_included(self):
        self.assertTrue(callable(register_external_run),'external registration missing')
        with tempfile.TemporaryDirectory() as d:
            project=Path(d)/'project';project.mkdir();external=Path(d)/'ssd/run';external.mkdir(parents=True)
            (external/'invocation.json').write_text(json.dumps({'config_only':False}))
            (external/'latest.pdparams').write_text('weights')
            register_external_run(project,external)
            self.assertIn(external.resolve(),discover_runs(project))
            with self.assertRaises(RuntimeError):require_quiescent_runs(project)
            (external/'exit-code.txt').write_text('0');require_quiescent_runs(project)
            pairs=gather_project_files(project)
            self.assertTrue(any(src==external.resolve()/'latest.pdparams' and 'external-runs' in rel.parts for src,rel in pairs))
