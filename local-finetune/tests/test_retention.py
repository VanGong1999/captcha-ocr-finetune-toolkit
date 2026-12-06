import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from retention import archive_checkpoint
except ImportError:
    archive_checkpoint = None


class RetentionTests(unittest.TestCase):
    def test_every_checkpoint_revision_remains(self):
        self.assertTrue(callable(archive_checkpoint), 'checkpoint retention missing')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for revision in ['one', 'two']:
                for suffix in ['.pdparams', '.pdopt', '.states']:
                    (root / ('latest' + suffix)).write_text(revision)
                archive_checkpoint(root, 'latest')
            versions = sorted((root / 'history').iterdir())
            self.assertEqual(len(versions), 2)
            self.assertEqual((versions[0] / 'latest.pdparams').read_text(), 'one')
            self.assertEqual((versions[1] / 'latest.pdopt').read_text(), 'two')
            self.assertTrue(all((v / 'SHA256SUMS.txt').exists() for v in versions))


if __name__ == '__main__':
    unittest.main()
