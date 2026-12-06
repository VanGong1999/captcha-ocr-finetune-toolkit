"""Focused CPU behavioral tests: precision, preservation, fail-closed contracts."""
import unittest
import torch
from averaging_candidate import average_states


class AveragingTests(unittest.TestCase):
    def fixture(self):
        return {'weight': torch.tensor([1., 3.], dtype=torch.float32),
                'running_mean': torch.tensor([-0., 2.], dtype=torch.float32),
                'count': torch.tensor(4, dtype=torch.int64)}

    def test_average_avoids_fp32_overflow_and_preserves_buffers(self):
        # FP32 accumulation would overflow; FP64 mean stays finite.
        a, b = self.fixture(), self.fixture()
        a['weight'] = torch.tensor([3e38, 2.], dtype=torch.float32)
        b['weight'] = torch.tensor([3e38, 6.], dtype=torch.float32)
        out = average_states(a, b, {'weight'})
        self.assertTrue(torch.equal(out['weight'], torch.tensor([3e38, 4.])))
        self.assertTrue(torch.signbit(out['running_mean'][0]))
        self.assertEqual(out['count'].item(), 4)
        self.assertEqual(out['weight'].dtype, torch.float32)
        self.assertEqual(a['weight'][1].item(), 2.)
        self.assertEqual(b['weight'][1].item(), 6.)
        self.assertNotEqual(out['running_mean'].data_ptr(), a['running_mean'].data_ptr())

    def test_rejects_changed_frozen_float_or_integer_buffer(self):
        for key, replacement in [('running_mean', torch.tensor([0., 2.])),
                                 ('running_mean', torch.tensor([-0., 9.])),
                                 ('count', torch.tensor(5))]:
            with self.subTest(key=key, value=replacement):
                a, b = self.fixture(), self.fixture()
                b[key] = replacement
                with self.assertRaises(ValueError):
                    average_states(a, b, {'weight'})

    def test_rejects_nonfinite_anywhere(self):
        for key in ('weight', 'running_mean'):
            for value in (float('nan'), float('inf')):
                with self.subTest(key=key, value=value):
                    a, b = self.fixture(), self.fixture()
                    a[key][0] = value
                    with self.assertRaises(ValueError):
                        average_states(a, b, {'weight'})

    def test_rejects_key_shape_dtype_and_parameter_contract_mismatch(self):
        for change in ('keys', 'shape', 'dtype', 'parameter_name', 'nonfloat_parameter'):
            with self.subTest(change=change):
                a, b = self.fixture(), self.fixture()
                names = {'weight'}
                if change == 'keys': del b['count']
                if change == 'shape': b['weight'] = torch.tensor([[1., 3.]])
                if change == 'dtype': b['weight'] = b['weight'].double()
                if change == 'parameter_name': names.add('missing')
                if change == 'nonfloat_parameter': names.add('count')
                with self.assertRaises(ValueError):
                    average_states(a, b, names)


if __name__ == '__main__': unittest.main()
