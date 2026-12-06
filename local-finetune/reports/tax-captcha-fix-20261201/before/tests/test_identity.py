import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from identity import dataset_identity, require_same_identity
except ImportError:
    dataset_identity = require_same_identity = None


class IdentityTests(unittest.TestCase):
    def test_partial_or_wrong_shape_resume_is_rejected(self):
        from identity import require_exact_model_state
        import numpy as np
        expected = {'head': np.zeros((2, 3))}
        for params in [{}, {'head': np.zeros((3, 2))}, {**expected, 'extra': np.zeros(1)}]:
            with self.assertRaises(ValueError):
                require_exact_model_state(params, expected)
        require_exact_model_state({'head': np.ones((2, 3))}, expected)

    def test_resume_allows_relocation_but_rejects_changed_image_or_dictionary(self):
        self.assertTrue(callable(dataset_identity), 'dataset identity missing')
        import shutil
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'one'; source.mkdir()
            (source / 'a.png').write_bytes(b'image')
            for s in ['train', 'val']:
                (source / f'{s}.txt').write_text('a.png\tA\n')
            dictionary = root / 'dict.txt'; dictionary.write_text('A\n')
            identity = dataset_identity(source, dictionary)
            shutil.copytree(source, root / 'two')
            require_same_identity(identity, dataset_identity(root / 'two', dictionary))
            (root / 'two/a.png').write_bytes(b'changed pixels')
            with self.assertRaises(ValueError):
                require_same_identity(identity, dataset_identity(root / 'two', dictionary))
            dictionary.write_text('B\nA\n')
            with self.assertRaises(ValueError):
                require_same_identity(identity, dataset_identity(source, dictionary))
