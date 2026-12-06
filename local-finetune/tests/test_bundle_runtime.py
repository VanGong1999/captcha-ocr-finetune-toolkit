import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))


class RuntimeBundleTests(unittest.TestCase):
    def test_standalone_cli_can_import_without_original_checkout(self):
        try:
            from bundle_runtime import copy_runtime_scripts
        except ImportError:
            self.fail('Shared standalone runtime packager missing')
        with tempfile.TemporaryDirectory() as tmp:
            copy_runtime_scripts(ROOT/'scripts', Path(tmp)/'scripts')
            result = subprocess.run([sys.executable, 'scripts/mps_predict.py', '--help'], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--prompt', result.stdout)


if __name__ == '__main__':
    unittest.main()
