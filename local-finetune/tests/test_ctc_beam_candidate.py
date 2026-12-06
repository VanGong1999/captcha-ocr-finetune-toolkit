"""Independent path enumeration guards CTC merging, constraints and validation."""
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from ctc_beam_candidate import decode_ctc_beam
except ImportError:
    decode_ctc_beam = None


def enumerate_paths(p):
    totals = {}
    for path in itertools.product(range(p.shape[1]), repeat=p.shape[0]):
        probability = math.prod(float(p[t, token]) for t, token in enumerate(path))
        prefix = tuple(token for t, token in enumerate(path)
                       if token != 0 and (t == 0 or token != path[t - 1]))
        if probability:
            totals[prefix] = totals.get(prefix, 0.0) + probability
    return totals


class BeamCandidateTests(unittest.TestCase):
    def decode(self, p, chars, **kw):
        self.assertTrue(callable(decode_ctc_beam), 'CTC beam candidate decoder missing')
        return decode_ctc_beam(np.asarray(p), chars, **kw)

    def test_hand_calculated_sum_beats_greedy(self):
        # Greedy blank/blank => ''; A has .24+.24+.16=.64 probability.
        result = self.decode([[.6, .4], [.6, .4]], ['blank', 'a'])
        self.assertEqual(result['text'], 'A')
        self.assertEqual(result['raw_text'], 'a')
        self.assertAlmostEqual(math.exp(result['log_probability']), .64)
        self.assertEqual(result['status'], 'ok')

    def test_every_raw_prefix_matches_exhaustive_paths(self):
        # Any lost blank/nonblank state or incorrect repeat merge breaks this.
        rng = np.random.default_rng(42)
        for t in range(1, 6):
            p = rng.dirichlet([1, 1, 1], size=t)
            result = self.decode(p, ['blank', 'A', 'B'], beam_width=1000, top_k=3)
            observed = {tuple(c['token_indices']): math.exp(c['log_probability'])
                        for c in result['raw_candidates']}
            expected = enumerate_paths(p)
            self.assertEqual(observed.keys(), expected.keys())
            for prefix, probability in expected.items():
                self.assertAlmostEqual(observed[prefix], probability, places=12)
            self.assertAlmostEqual(sum(observed.values()), 1.0)

    def test_repeat_without_blank_collapses_and_blank_separates(self):
        for ids, expected in [([1, 1], 'Y'), ([1, 0, 1], 'YY'), ([1, 2], 'YY')]:
            with self.subTest(ids=ids):
                p = np.eye(3)[ids]
                self.assertEqual(self.decode(p, ['blank', 'y', 'Y'])['text'], expected)

    def test_case_merging_only_after_true_ctc(self):
        result = self.decode([[0, .4, .6]], ['blank', 'y', 'Y'])
        self.assertEqual(len(result['candidates']), 1)
        self.assertEqual(len(result['raw_candidates']), 2)
        self.assertAlmostEqual(math.exp(result['log_probability']), 1)
        self.assertEqual(result['raw_text'], 'Y')
        self.assertEqual(self.decode([[0, 1]], ['blank', 'ß'])['text'], 'ß')

    def test_allowed_indices_keeps_blank_and_original_path_mass(self):
        result = self.decode([[.2, .7, .1], [.2, .7, .1]], ['blank', 'A', 'B'],
                             allowed_indices=[2], beam_width=100)
        self.assertEqual({c['text'] for c in result['candidates']}, {'', 'B'})
        self.assertAlmostEqual(sum(math.exp(c['log_probability']) for c in result['candidates']), .09)
        self.assertEqual(self.decode([[1, 0]], ['blank', 'A'], allowed_indices=[])['text'], '')

    def test_lengths_only_select_final_candidate_and_fallback(self):
        p = [[.6, .4], [.6, .4]]
        ordinary = self.decode(p, ['blank', 'a'])
        selected = self.decode(p, ['blank', 'a'], lengths=[0])
        self.assertEqual(selected['text'], '')
        self.assertTrue(selected['length_constraint_satisfied'])
        self.assertEqual(ordinary['raw_candidates'], selected['raw_candidates'])
        fallback = self.decode(p, ['blank', 'a'], lengths=[2])
        self.assertEqual(fallback['text'], 'A')
        self.assertEqual(fallback['status'], 'length_fallback')
        self.assertTrue(fallback['length_fallback'])
        self.assertFalse(fallback['length_constraint_satisfied'])

    def test_top_k_approximation_and_blank_retention(self):
        result = self.decode([[.01, .6, .39]], ['blank', 'A', 'B'], top_k=1)
        self.assertEqual({c['text'] for c in result['candidates']}, {'', 'A'})
        self.assertTrue(result['approximate'])
        self.assertTrue(result['top_k_pruned'])
        self.assertFalse(result['beam_pruned'])
        self.assertFalse(self.decode([[.2, .8]], ['blank', 'A'])['approximate'])
        self.assertTrue(self.decode([[.2, .8]], ['blank', 'A'], beam_width=1)['beam_pruned'])

    def test_empty_time_and_impossible_filtered_path(self):
        result = self.decode(np.empty((0, 2)), ['blank', 'A'])
        self.assertEqual(result['text'], '')
        self.assertEqual(result['log_probability'], 0)
        impossible = self.decode([[0, 1]], ['blank', 'A'], allowed_indices=[])
        self.assertEqual(impossible['status'], 'no_valid_path')
        self.assertEqual(impossible['candidates'], [])
        self.assertEqual(impossible['log_probability'], -math.inf)

    def test_invalid_inputs(self):
        invalid = [
            ([[float('nan'), 0]], ['blank', 'A'], {}),
            ([[float('inf'), 0]], ['blank', 'A'], {}),
            ([[-.1, 1.1]], ['blank', 'A'], {}),
            ([[.2, .2]], ['blank', 'A'], {}),
            ([[0, 0]], ['blank', 'A'], {}),
            ([[1, 0]], ['blank'], {}),
            ([1, 0], ['blank', 'A'], {}),
            ([[1, 0]], ['blank', ''], {}),
            ([[1, 0]], ['blank', 1], {}),
            ([[1, 0, 0]], ['blank', 'A', 'A'], {}),
            ([[1, 0]], ['blank', 'A'], {'beam_width': 0}),
            ([[1, 0]], ['blank', 'A'], {'beam_width': True}),
            ([[1, 0]], ['blank', 'A'], {'top_k': 1.5}),
            ([[1, 0]], ['blank', 'A'], {'allowed_indices': [2]}),
            ([[1, 0]], ['blank', 'A'], {'allowed_indices': [-1]}),
            ([[1, 0]], ['blank', 'A'], {'allowed_indices': [1.0]}),
            ([[1, 0]], ['blank', 'A'], {'lengths': [-1]}),
            ([[1, 0]], ['blank', 'A'], {'lengths': []}),
            ([[1, 0]], ['blank', 'A'], {'lengths': [True]}),
        ]
        for p, chars, kw in invalid:
            with self.subTest(p=p, chars=chars, kw=kw):
                with self.assertRaises(ValueError):
                    self.decode(p, chars, **kw)


if __name__ == '__main__':
    unittest.main()
