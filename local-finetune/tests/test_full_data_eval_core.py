"""Synthetic CPU evaluation tests; no label/model/image or test-set access."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from full_data_eval_core import canonical_record, prediction_from_cache, score_business
except ImportError:
    canonical_record = prediction_from_cache = score_business = None


def packed(p, indices=None, original_classes=None):
    p = np.asarray(p, dtype=np.float64)
    indices = list(range(p.shape[1])) if indices is None else indices
    return {'indices': indices, 'probabilities': p, 'tail_mass': 1 - p.sum(axis=1),
            'original_classes': original_classes or p.shape[1], 'top_k': 16,
            'allowed_set_hashes': []}


class EvalCoreTests(unittest.TestCase):
    def require(self, function):
        self.assertTrue(callable(function), 'full-data CPU evaluation core missing')

    def predict(self, record, characters, **kwargs):
        self.require(prediction_from_cache)
        return prediction_from_cache(record, characters, original_width=160,
                                     resized_width=160, **kwargs)

    def test_legacy_black_is_all_and_explicit_black_is_literal(self):
        self.require(canonical_record)
        row = {'id': 'x', 'text': 'a税B', 'colors': ['red', 'black', 'blue'],
               'requested_colors': ['black'], 'target_color': 'black', 'answer': '税'}
        original = copy.deepcopy(row)
        fixed = canonical_record(row)
        self.assertEqual(fixed['target_mode'], 'all')
        self.assertEqual(fixed['truth_answer'], 'a税B')
        self.assertEqual(fixed['stored_target_color'], 'black')
        self.assertEqual(fixed['stored_answer'], '税')
        self.assertEqual(fixed['text'], 'a税B')
        self.assertEqual(row, original)
        explicit = canonical_record({**row, 'requested_modes': ['black']})
        self.assertEqual(explicit['target_mode'], 'black')
        self.assertEqual(explicit['truth_answer'], '税')

    def test_greedy_excludes_winning_dummy_and_maps_original_indices(self):
        # Original token 2 mass .1 is retained; .85 dummy must never win.
        result = self.predict(packed([[.05, .10]], indices=[0, 2], original_classes=3),
                              ['blank', 'A', 'y'])
        self.assertEqual(result['text'], 'Y')
        self.assertEqual(result['raw_text'], 'y')
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['spans'][0]['steps'], [0])
        self.assertAlmostEqual(result['spans'][0]['center_x'], 159)
        self.assertAlmostEqual(result['confidence'], .10)

    def test_greedy_allowed_original_indices_and_true_ctc_repeats(self):
        p = np.eye(3)[[1, 1, 0, 1, 2]]
        result = self.predict(packed(p), ['blank', 'y', 'Y'])
        self.assertEqual(result['text'], 'YYY')
        self.assertEqual(result['raw_text'], 'yyY')
        self.assertEqual([s['steps'] for s in result['spans']], [[0, 1], [3], [4]])
        self.assertEqual([s['text'] for s in result['spans']], ['Y', 'Y', 'Y'])
        filtered = self.predict(packed([[.2, .7, .1]]), ['blank', 'A', 'B'], allowed_indices=[2])
        self.assertEqual(filtered['text'], '')
        self.assertEqual(filtered['confidence'], 0)

    def test_beam_changed_output_gets_fresh_viterbi_alignment(self):
        # Greedy blank,blank => empty; total A=.64. Viterbi A paths tie, alignment
        # must supply new spans despite greedy having none.
        record = packed([[.6, .4], [.6, .4]])
        chars = ['blank', 'a']
        self.assertEqual(self.predict(record, chars)['spans'], [])
        beam = self.predict(record, chars, method='beam')
        self.assertEqual(beam['text'], 'A')
        self.assertEqual(beam['raw_text'], 'a')
        self.assertEqual(len(beam['spans']), 1)
        self.assertEqual(beam['spans'][0]['steps'], [1])
        self.assertAlmostEqual(beam['spans'][0]['confidence'], .4)
        self.assertAlmostEqual(beam['confidence'], .4)
        self.assertEqual(beam['spans'][0]['raw_text'], 'a')

    def test_beam_raw_variant_preserves_yY_and_filters_dummy(self):
        result = self.predict(packed([[0, 1, 0], [0, 0, 1]]),
                              ['blank', 'y', 'Y'], method='beam')
        self.assertEqual(result['text'], 'YY')
        self.assertEqual([s['raw_text'] for s in result['spans']], ['y', 'Y'])
        self.assertEqual([s['steps'] for s in result['spans']], [[0], [1]])
        dummy = self.predict(packed([[.05, .10]], indices=[0, 2], original_classes=3),
                             ['blank', 'A', 'B'], method='beam')
        self.assertEqual(dummy['text'], 'B')
        self.assertAlmostEqual(dummy['confidence'], .1)

    def test_no_valid_path_is_retained_and_lengths_report_fallback(self):
        result = self.predict(packed([[0, 0]], indices=[0, 1], original_classes=3),
                              ['blank', 'A', 'B'])
        self.assertEqual(result['status'], 'no_valid_path')
        self.assertEqual(result['text'], '')
        self.assertEqual(result['spans'], [])
        fallback = self.predict(packed([[.6, .4]]), ['blank', 'A'], method='beam', lengths=[3])
        self.assertEqual(fallback['status'], 'length_fallback')

    def test_geometry_maps_padded_steps_and_rejects_bad_configuration(self):
        self.require(prediction_from_cache)
        result = prediction_from_cache(packed([[0, 1], [1, 0], [1, 0], [1, 0]]),
                                       ['blank', 'A'], original_width=100, resized_width=200,
                                       padded_width=320)
        self.assertAlmostEqual(result['spans'][0]['center_x'], 20)
        for kwargs in [{'original_width': 0, 'resized_width': 100},
                       {'original_width': 100, 'resized_width': float('nan')},
                       {'original_width': 100, 'resized_width': 100, 'method': 'unknown'},
                       {'original_width': 100, 'resized_width': 100, 'allowed_indices': [2]}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    prediction_from_cache(packed([[.4, .6]]), ['blank', 'A'], **kwargs)

    def test_strict_whole_string_business_metrics_empty_truth_and_review(self):
        self.require(score_business)
        rows = [
            {'id': 'a', 'text': 'AB', 'truth_answer': 'A', 'target_mode': 'red'},
            {'id': 'b', 'text': 'CD', 'truth_answer': '', 'target_mode': 'black'},
            {'id': 'c', 'text': 'EF', 'truth_answer': 'EF', 'target_mode': 'all'},
            {'id': 'd', 'text': 'GH', 'truth_answer': 'G', 'target_mode': 'red'},
        ]
        preds = [
            {'id': 'a', 'full_text': 'A', 'answer': 'A', 'status': 'ok'},
            {'id': 'b', 'full_text': 'CD', 'answer': '', 'status': 'ok'},
            {'id': 'c', 'full_text': 'EF', 'answer': 'EF', 'status': 'needs_review'},
            {'id': 'd', 'full_text': 'GH', 'answer': 'XG', 'status': 'ok'},
        ]
        result = score_business(rows, preds)
        self.assertEqual(result['n'], 4)
        self.assertEqual(result['full_exact'], 3)
        self.assertAlmostEqual(result['full_cer'], 1 / 8)
        self.assertEqual(result['business_exact'], 3)
        self.assertEqual(result['accepted_exact'], 1)
        self.assertEqual(result['coverage'], .5)
        self.assertEqual(result['empty_truth_count'], 1)
        self.assertEqual(result['by_mode']['red']['n'], 2)
        self.assertEqual(result['by_mode']['black']['accepted_exact'], 0)

    def test_beam_length_generator_is_applied_after_validation(self):
        result = self.predict(packed([[.6, .4], [.6, .4]]), ['blank', 'A'],
                              method='beam', lengths=(n for n in [0]))
        self.assertEqual(result['text'], '')
        self.assertEqual(result['status'], 'ok')

    def test_error_status_never_accepted_and_unicode_is_preserved(self):
        self.require(score_business)
        rows = [{'id': 'a', 'text': 'a税', 'truth_answer': 'a税', 'target_mode': 'all'},
                {'id': 'b', 'text': 'ß', 'truth_answer': 'ß', 'target_mode': 'all'}]
        for status in ['no_valid_path', 'failed', 'error', 'needs_review']:
            with self.subTest(status=status):
                preds = [{'id': 'a', 'full_text': 'A税', 'answer': 'A税', 'status': status},
                         {'id': 'b', 'full_text': 'SS', 'answer': 'SS', 'status': 'ok'}]
                score = score_business(rows, preds)
                self.assertEqual(score['full_exact'], 1)
                self.assertEqual(score['business_exact'], 1)
                self.assertEqual(score['accepted_exact'], 0)
                self.assertEqual(score['coverage'], .5)

    def test_metrics_reject_missing_duplicate_or_reordered_ids(self):
        self.require(score_business)
        rows = [{'id': 'a', 'text': 'A', 'truth_answer': 'A'},
                {'id': 'b', 'text': 'B', 'truth_answer': 'B'}]
        preds = [{'id': 'a', 'answer': 'A', 'full_text': 'A', 'status': 'ok'},
                 {'id': 'b', 'answer': '', 'full_text': '', 'status': 'no_valid_path'}]
        result = score_business(rows, preds)
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['full_exact'], 1)
        self.assertEqual(result['accepted_exact'], 1)
        for bad_rows, bad_preds in [(rows, preds[:1]), (rows, preds[::-1]),
                                   ([rows[0], rows[0]], [preds[0], preds[0]])]:
            with self.subTest(bad_preds=bad_preds):
                with self.assertRaises(ValueError):
                    score_business(bad_rows, bad_preds)
        self.assertEqual(score_business([], [])['n'], 0)


if __name__ == '__main__':
    unittest.main()
