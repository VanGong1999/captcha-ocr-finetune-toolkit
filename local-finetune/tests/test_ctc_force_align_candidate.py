"""Behavioral regressions for CPU-only Viterbi alignment; no real model or labels."""
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from ctc_force_align_candidate import force_align_ctc
except ImportError:
    force_align_ctc = None


def collapsed(path):
    return [token for i, token in enumerate(path)
            if token and (i == 0 or token != path[i - 1])]


class ForceAlignTests(unittest.TestCase):
    def align(self, p, target):
        self.assertTrue(callable(force_align_ctc), 'CTC force aligner missing')
        return force_align_ctc(np.asarray(p), target)

    def test_hand_calculated_best_path_and_new_token_spans(self):
        # Most probable valid A,B path is A,A,B: .8*.6*.7=.336.
        p = [[.1, .8, .1], [.3, .6, .1], [.2, .1, .7]]
        result = self.align(p, [1, 2])
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(math.exp(result['log_probability']), .336)
        self.assertEqual(result['frame_tokens'], [1, 1, 2])
        self.assertEqual(result['frame_states'], [1, 1, 3])
        self.assertEqual(result['spans'], [
            {'target_position': 0, 'token_index': 1, 'steps': [0, 1]},
            {'target_position': 1, 'token_index': 2, 'steps': [2]},
        ])

    def test_viterbi_score_and_path_match_exhaustive_enumeration(self):
        # A wrong stay/advance/skip rule or probability sum breaks this oracle.
        rng = np.random.default_rng(703)
        targets = [[], [1], [2], [1, 1], [1, 2], [2, 1], [1, 2, 1]]
        for t in range(5):
            p = rng.dirichlet([1, 1, 1], size=t)
            for target in targets:
                with self.subTest(t=t, target=target):
                    paths = [(math.prod(float(p[i, token]) for i, token in enumerate(path)), path)
                             for path in itertools.product(range(3), repeat=t)
                             if collapsed(path) == target]
                    result = self.align(p, target)
                    if not paths:
                        self.assertEqual(result['status'], 'no_valid_path')
                        continue
                    self.assertEqual(result['status'], 'ok')
                    best_probability = max(prob for prob, _ in paths)
                    self.assertAlmostEqual(math.exp(result['log_probability']), best_probability, places=12)
                    self.assertEqual(collapsed(result['frame_tokens']), target)
                    self.assertAlmostEqual(math.prod(float(p[i, token]) for i, token in
                                          enumerate(result['frame_tokens'])), best_probability, places=12)
                    self.assertEqual(len(result['frame_states']), t)
                    self.assertEqual([s['token_index'] for s in result['spans']], target)
                    for position, span in enumerate(result['spans']):
                        self.assertTrue(span['steps'])
                        self.assertEqual(span['steps'], [i for i, state in enumerate(result['frame_states'])
                                                       if state == 2 * position + 1])

    def test_repeated_tokens_need_a_blank(self):
        impossible = self.align([[0, 1], [0, 1]], [1, 1])
        self.assertEqual(impossible['status'], 'no_valid_path')
        result = self.align([[0, 1], [1, 0], [0, 1]], [1, 1])
        self.assertEqual(result['frame_tokens'], [1, 0, 1])
        self.assertEqual(result['frame_states'], [1, 2, 3])
        self.assertEqual([s['steps'] for s in result['spans']], [[0], [2]])
        self.assertEqual(result['log_probability'], 0)

    def test_zeros_make_alignment_impossible_without_nan(self):
        for p, target in [([[1, 0]], [1]), ([[0, 1]], []), ([[0, 1, 0]], [2])]:
            with self.subTest(target=target):
                result = self.align(p, target)
                self.assertEqual(result['status'], 'no_valid_path')
                self.assertEqual(result['log_probability'], -math.inf)
                self.assertEqual(result['spans'], [])
                self.assertEqual(result['frame_states'], [])
                self.assertEqual(result['frame_tokens'], [])

    def test_empty_target_empty_time_and_single_frame_boundaries(self):
        empty = self.align(np.empty((0, 2)), [])
        self.assertEqual(empty['status'], 'ok')
        self.assertEqual(empty['log_probability'], 0)
        self.assertEqual(empty['spans'], [])
        self.assertEqual(self.align(np.empty((0, 2)), [1])['status'], 'no_valid_path')
        blank = self.align([[.3, .7], [.4, .6]], [])
        self.assertEqual(blank['frame_states'], [0, 0])
        self.assertEqual(blank['frame_tokens'], [0, 0])
        self.assertAlmostEqual(math.exp(blank['log_probability']), .12)
        token = self.align([[.3, .7]], [1])
        self.assertEqual(token['spans'][0]['steps'], [0])
        self.assertEqual(self.align([[1]], [])['log_probability'], 0)

    def test_log_domain_avoids_long_path_probability_underflow(self):
        p = np.tile([.5, .5], (1200, 1))
        result = self.align(p, [])
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(math.isfinite(result['log_probability']))
        self.assertAlmostEqual(result['log_probability'], 1200 * math.log(.5), places=8)

    def test_invalid_probabilities_and_token_indices_are_rejected(self):
        invalid = [
            ([[float('nan'), 0]], [1]), ([[float('inf'), 0]], [1]),
            ([[-.1, 1.1]], [1]), ([[.2, .2]], [1]), ([[0, 0]], []),
            ([1, 0], []), (np.empty((2, 0)), []), ([[1j, 0]], []),
            ([[True, False]], []), ([['1', '0']], []),
            ([[1, 0]], [0]), ([[1, 0]], [-1]), ([[1, 0]], [2]),
            ([[1, 0]], [1.0]), ([[1, 0]], [True]), ([[1, 0]], None),
            ([[1, 0]], [[1]]),
        ]
        for p, target in invalid:
            with self.subTest(target=target, p=p):
                with self.assertRaises(ValueError):
                    self.align(p, target)


if __name__ == '__main__':
    unittest.main()
