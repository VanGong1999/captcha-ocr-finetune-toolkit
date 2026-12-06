import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from launch import create_run_directory
except ImportError:
    create_run_directory = None


class RunStorageTests(unittest.TestCase):
    def test_external_run_root_preserves_existing_runs_and_rejects_escape(self):
        self.assertTrue(callable(create_run_directory), 'external run storage missing')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'ssd'
            output = create_run_directory(root, 'real-v1')
            self.assertEqual(output, root.resolve() / 'real-v1')
            with self.assertRaises(FileExistsError):
                create_run_directory(root, 'real-v1')
            with self.assertRaises(ValueError):
                create_run_directory(root, '../escape')
