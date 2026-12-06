import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Run with the isolated MPS environment for PyTorch checks')
class WarmStartTests(unittest.TestCase):
    def test_loads_weights_but_does_not_restore_adam_and_records_lineage(self):
        from mps_resume import write_checksum
        from mps_warmstart import warm_start_model
        with tempfile.TemporaryDirectory() as tmp:
            source = torch.nn.Linear(2, 3)
            optimizer = torch.optim.AdamW(source.parameters())
            source(torch.ones(1, 2)).sum().backward(); optimizer.step()
            checkpoint = Path(tmp) / 'old.pt'
            torch.save(dict(model=source.state_dict(), characters=['blank','A','B'],
                            optimizer=optimizer.state_dict(), epoch=7), checkpoint)
            write_checksum(checkpoint)
            target = torch.nn.Linear(2, 3)
            fresh = torch.optim.AdamW(target.parameters())
            lineage = warm_start_model(checkpoint, target, ['blank','A','B'])
            self.assertTrue(torch.equal(source.weight, target.weight))
            self.assertFalse(fresh.state)
            self.assertEqual(lineage['parent_epoch'], 7)
            self.assertFalse(lineage['optimizer_restored'])

    def test_rejects_vocabulary_shape_and_digest_changes_before_mutation(self):
        from mps_resume import write_checksum
        from mps_warmstart import warm_start_model
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'source.pt'
            source = torch.nn.Linear(2, 3)
            torch.save(dict(model=source.state_dict(), characters=['blank','A','B'], epoch=0), checkpoint)
            write_checksum(checkpoint)
            target = torch.nn.Linear(2, 3)
            before = target.weight.detach().clone()
            with self.assertRaisesRegex(ValueError, 'vocabulary'):
                warm_start_model(checkpoint, target, ['blank','B','A'])
            self.assertTrue(torch.equal(before, target.weight))
            with self.assertRaisesRegex(ValueError, 'layout|shape'):
                warm_start_model(checkpoint, torch.nn.Linear(4, 3), ['blank','A','B'])
            with checkpoint.open('ab') as stream: stream.write(b'broken')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                warm_start_model(checkpoint, target, ['blank','A','B'])
            self.assertTrue(torch.equal(before, target.weight))


if __name__ == '__main__':
    unittest.main()
