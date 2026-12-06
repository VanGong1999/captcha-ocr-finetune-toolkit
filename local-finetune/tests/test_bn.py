import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from adaptation import freeze_batchnorm_statistics
except ImportError:
    freeze_batchnorm_statistics = None


class BNTests(unittest.TestCase):
    def test_small_batch_finetuning_preserves_pretrained_running_statistics(self):
        self.assertTrue(callable(freeze_batchnorm_statistics), 'BN freeze missing')
        import paddle
        model = paddle.nn.Sequential(paddle.nn.Conv2D(3, 4, 1), paddle.nn.BatchNorm2D(4))
        before = model[1]._mean.numpy().copy()
        freeze_batchnorm_statistics(model)
        model.train()
        loss = model(paddle.ones([2, 3, 8, 8]) * 20).mean()
        loss.backward()
        self.assertTrue((model[1]._mean.numpy() == before).all())
        self.assertIsNotNone(model[0].weight.grad)
