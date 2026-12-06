import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from backup import require_quiescent_runs
except ImportError:
    require_quiescent_runs = None


class BackupTests(unittest.TestCase):
    def test_active_training_cannot_be_certified_as_consistent_backup(self):
        self.assertTrue(callable(require_quiescent_runs), 'quiescence guard missing')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); run = root / 'runs/one'; run.mkdir(parents=True)
            (run / 'invocation.json').write_text(json.dumps({'config_only': False}))
            with self.assertRaises(RuntimeError):
                require_quiescent_runs(root)
            (run / 'exit-code.txt').write_text('0')
            require_quiescent_runs(root)
