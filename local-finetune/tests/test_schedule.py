import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from adaptation import restart_schedule
except ImportError:
    restart_schedule = None


class ScheduleTests(unittest.TestCase):
    def test_extending_finished_cosine_requires_explicit_restart(self):
        self.assertTrue(callable(restart_schedule), 'schedule restart missing')
        import paddle
        schedule = paddle.optimizer.lr.CosineAnnealingDecay(1e-5, T_max=8)
        schedule.set_state_dict({'last_epoch': 4, 'last_lr': 0.0})
        schedule.step()
        self.assertEqual(schedule(), 0.0)
        restart_schedule(schedule, 1e-5)
        self.assertEqual(schedule(), 1e-5)
        schedule.step()
        self.assertGreater(schedule(), 0.0)
