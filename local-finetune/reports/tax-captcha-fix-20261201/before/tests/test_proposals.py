import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from proposals import ctc_spans, suggest_colors, review_draft
except ImportError:
    ctc_spans = suggest_colors = review_draft = None


class ProposalTests(unittest.TestCase):
    def test_repeated_ctc_letters_and_uppercase_preserve_position(self):
        self.assertTrue(callable(ctc_spans), 'CTC alignment missing')
        probs = np.full((7, 3), .01)
        for t, token in enumerate([1, 1, 0, 1, 2, 2, 0]):
            probs[t, token] = .98
        spans = ctc_spans(probs, ['blank', 'y', 'A'], original_width=70, resized_width=70, padded_width=70)
        self.assertEqual(''.join(s['text'] for s in spans), 'YYA')
        self.assertEqual([s['steps'] for s in spans], [[0, 1], [3], [4, 5]])

    def test_color_suggestions_ignore_saturated_background_and_keep_text_color(self):
        self.assertTrue(callable(suggest_colors), 'color suggestions missing')
        image = np.full((50, 120, 3), [125, 125, 240], dtype=np.uint8)
        # Gray-red background plus black, yellow and blue strokes, BGR.
        image[12:36, 12:18] = [25, 25, 25]
        image[12:36, 52:58] = [0, 220, 220]
        image[12:36, 92:98] = [220, 25, 25]
        spans = [dict(center_x=x) for x in [15, 55, 95]]
        result = suggest_colors(image, spans)
        self.assertEqual([r['color'] for r in result], ['black', 'yellow', 'blue'])

    def test_human_annotation_always_wins_and_proposals_remain_unreviewed(self):
        self.assertTrue(callable(review_draft), 'review draft missing')
        row = dict(id='a', requested_colors=['red'])
        proposal = dict(id='a', text='AY', colors=['red', 'black'], status='suggested')
        draft = review_draft(row, None, proposal)
        self.assertEqual(draft['text'], 'AY')
        self.assertEqual(draft['answer'], 'A')
        self.assertEqual(draft['status'], 'suggested')
        human = dict(id='a', text='人', colors=['blue'], target_color='red', answer='', status='reviewed')
        self.assertEqual(review_draft(row, human, proposal), human)
