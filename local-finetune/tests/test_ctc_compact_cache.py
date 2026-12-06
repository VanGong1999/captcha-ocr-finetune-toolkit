"""CPU-only cache contracts: retained-search mass and Viterbi spans, not full CTC."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ctc_beam_candidate import decode_ctc_beam
from ctc_force_align_candidate import force_align_ctc
try:
    from ctc_compact_cache import pack_ctc, compact_ctc
except ImportError:
    pack_ctc = compact_ctc = None


class CompactCacheTests(unittest.TestCase):
    def pack(self, p, allowed_sets, **kw):
        self.assertTrue(callable(pack_ctc), 'CTC compact cache missing')
        return pack_ctc(p, allowed_sets, **kw)

    def test_union_preserves_all_frames_and_direct_omitted_sum(self):
        p = np.array([[.1, .6, .2, .05, .05], [.3, .01, .39, .1, .2]])
        record = self.pack(p, [range(5), [3]], top_k=1)
        np.testing.assert_array_equal(record['indices'], [0, 1, 2, 3])
        np.testing.assert_array_equal(record['probabilities'], p[:, :4])
        np.testing.assert_array_equal(record['tail_mass'], p[:, 4])
        self.assertEqual(record['original_classes'], 5)
        self.assertEqual(record['top_k'], 1)
        result = compact_ctc(record)
        np.testing.assert_array_equal(result, p)
        # Below-top-k emissions of a retained token must survive for alignment.
        self.assertEqual(result[1, 1], .01)
        p[:] = 0
        self.assertEqual(record['probabilities'][0, 1], .6)

    def test_tail_is_summed_directly_without_cancellation_or_renormalization(self):
        p = np.array([[1., 2. ** -70, 2. ** -69]])
        record = self.pack(p, [], top_k=1)
        np.testing.assert_array_equal(record['indices'], [0])
        self.assertEqual(record['tail_mass'][0], 3 * 2. ** -70)
        self.assertEqual(compact_ctc(record)[0, 0], 1.)

    def test_ties_choose_original_id_positive_only_and_always_blank(self):
        p = np.array([[0., .25, .25, .25, .25, 0.]])
        record = self.pack(p, [[5, 4, 3, 2, 1]], top_k=2)
        np.testing.assert_array_equal(record['indices'], [0, 1, 2])
        np.testing.assert_array_equal(record['tail_mass'], [.5])
        zeros = self.pack([[1., 0., 0.]], [range(3)])
        np.testing.assert_array_equal(zeros['indices'], [0])
        np.testing.assert_array_equal(compact_ctc(zeros), [[1., 0.]])

    def test_row_sum_tolerance_does_not_change_omitted_mass(self):
        # A valid nearly-normalized row can have aggregate tail just above 1.
        record = self.pack([[0., .5, .5 + 2. ** -20]], [], top_k=1)
        np.testing.assert_array_equal(compact_ctc(record), [[0., 1. + 2. ** -20]])

    def test_hashes_are_stable_for_same_filter_semantics(self):
        p = [[.2, .3, .5]]
        a = self.pack(p, [[2, 1, 1], [1]], top_k=1)['allowed_set_hashes']
        b = self.pack(p, [{0, 1, 2}, [0, 1]], top_k=1)['allowed_set_hashes']
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2)
        self.assertNotEqual(a[0], a[1])
        self.assertTrue(all(isinstance(h, str) and len(h) == 64 for h in a))

    def assert_search_and_alignment(self, p, filters, top_k):
        chars = ['blank'] + [f't{i}' for i in range(1, p.shape[1])]
        record = self.pack(p, filters, top_k=top_k)
        ids = list(record['indices'])
        reverse = {int(original): small for small, original in enumerate(ids)}
        small = compact_ctc(record)
        small_chars = [chars[i] for i in ids] + ['__omitted_mass__']
        for allowed in filters:
            # Dummy omitted mass is deliberately absent from the allowed filter.
            mapped = [reverse[i] for i in allowed if i in reverse]
            before = decode_ctc_beam(p, chars, top_k=top_k, beam_width=12,
                                     allowed_indices=allowed)
            after = decode_ctc_beam(small, small_chars, top_k=top_k, beam_width=12,
                                    allowed_indices=mapped)
            for key in ['text', 'raw_text', 'status', 'log_probability']:
                self.assertEqual(before[key], after[key])
            self.assertEqual([(c['text'], c['log_probability']) for c in before['candidates']],
                             [(c['text'], c['log_probability']) for c in after['candidates']])
            self.assertEqual(len(before['raw_candidates']), len(after['raw_candidates']))
            for original, cached in zip(before['raw_candidates'], after['raw_candidates']):
                target = original['token_indices']
                self.assertEqual(target, [ids[i] for i in cached['token_indices']])
                self.assertEqual(original['log_probability'], cached['log_probability'])
                full_align = force_align_ctc(p, target)
                cache_align = force_align_ctc(small, [reverse[i] for i in target])
                for key in ['status', 'log_probability', 'frame_states']:
                    self.assertEqual(full_align[key], cache_align[key])
                self.assertEqual(full_align['frame_tokens'], [ids[i] for i in cache_align['frame_tokens']])
                self.assertEqual(full_align['spans'], [dict(span, token_index=ids[span['token_index']])
                                                      for span in cache_align['spans']])

    def test_original_and_compact_beam_and_alignment_under_global_and_tax_filters(self):
        rng = np.random.default_rng(914)
        for frames in [1, 4, 7]:
            for top_k in [1, 3, 16]:
                p = rng.dirichlet(np.ones(60), size=frames)
                self.assert_search_and_alignment(p, [set(range(60)), {2, 5, 12, 31}, set()], top_k)

    def test_ties_zeros_blank_only_and_empty_time_consumer_equivalence(self):
        cases = [np.full((4, 6), 1 / 6), np.eye(6)[[2, 0, 2, 1]],
                 np.ones((3, 1)), np.empty((0, 6))]
        for p in cases:
            with self.subTest(shape=p.shape):
                self.assert_search_and_alignment(p, [set(range(p.shape[1])), set()], 2)
        empty = self.pack(np.empty((0, 6)), [range(6)])
        self.assertEqual(empty['probabilities'].shape, (0, 1))
        self.assertEqual(compact_ctc(empty).shape, (0, 2))

    def test_invalid_probabilities_filters_and_top_k(self):
        invalid_p = [[[np.nan, 0]], [[np.inf, 0]], [[-.1, 1.1]], [[.2, .2]],
                     [[0, 0]], [1, 0], np.empty((2, 0)), [[1j, 0]],
                     [[True, False]], [['1', '0']], None, [[1], [1, 0]]]
        for p in invalid_p:
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    self.pack(p, [])
        for filters in [None, [None], [[2]], [[-1]], [[1.]], [[True]], [[[1]]]]:
            with self.subTest(filters=filters):
                with self.assertRaises(ValueError):
                    self.pack([[1., 0.]], filters)
        for k in [0, -1, True, 1.5, None]:
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    self.pack([[1., 0.]], [], top_k=k)


if __name__ == '__main__':
    unittest.main()
