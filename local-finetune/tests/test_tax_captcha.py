import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class TaxCaptchaTests(unittest.TestCase):
    def test_prompts_distinguish_full_text_and_literal_black_and_refuse_unknown(self):
        try:
            from tax_captcha import parse_prompt
        except ImportError:
            self.fail('Tax prompt parser is missing')
        for prompt, mode in [('请输入验证码文字', 'all'), ('请输入验证码图片中文字', 'all'),
                             (' 请输入验证码图片中 蓝色文字 ', 'blue'), ('请输入红色文字', 'red'),
                             ('请输入验证码图片中黄色文字', 'yellow'), ('请输入黑色文字', 'black')]:
            self.assertEqual(parse_prompt(prompt), mode)
        for prompt in ['', '请点击蓝色图片', '请输入红色和蓝色文字', '请输入绿色文字', '错误：请输入验证码文字']:
            with self.assertRaises(ValueError):
                parse_prompt(prompt)

    def test_all_answer_preserves_mixed_color_characters_and_black_filters(self):
        from mps_predict import build_result
        image = np.full((50, 120, 3), 255, np.uint8)
        image[10:35, 16:24] = (0, 0, 255)
        image[10:35, 76:84] = (0, 0, 0)
        full = dict(text='A中', confidence=.95, spans=[dict(text='A', center_x=20, confidence=.95), dict(text='中', center_x=80, confidence=.95)])
        config = dict(localization=dict(offset=0, radius=6, fraction=.3, saturation=150), thresholds={c:2 for c in ['red', 'blue', 'yellow', 'black']})
        mask = dict(text='中', confidence=.95, mask_present=True)
        result = build_result(image, 'all', full, mask, config, {})
        self.assertEqual(result['answer'], 'A中')
        self.assertEqual(result['full_colors'], ['red', 'black'])
        self.assertEqual(result['selected_view'], 'full')
        self.assertEqual(build_result(image, 'black', full, mask, config, {})['answer'], '中')

    def test_all_label_and_draft_preserve_human_history(self):
        from pipeline import validate_label
        from proposals import review_draft
        row = dict(id='a', requested_colors=['black'], requested_modes=['all'])
        proposal = dict(text='A中', colors=['red', 'black'])
        draft = review_draft(row, None, proposal)
        self.assertEqual(draft['target_color'], 'all')
        self.assertEqual(draft['answer'], 'A中')
        human = dict(id='a', text='A中', colors=['red', 'black'], target_color='black', answer='中', status='reviewed')
        self.assertEqual(review_draft(row, human, proposal), human)
        all_label = dict(human, target_color='all', answer='A中')
        self.assertEqual(validate_label(row, all_label, set('A中')), all_label)
        with self.assertRaises(ValueError):
            validate_label(row, dict(all_label, answer='中'), set('A中'))

    def test_inventory_uses_prompt_sidecar_and_checks_image_identity(self):
        from pipeline import inspect_images
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'all-1.png'
            Image.new('RGB', (120, 50), 'white').save(path)
            meta = dict(source_prompt='请输入验证码文字', target_mode='all', image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.with_suffix('.json').write_text(json.dumps(meta))
            row = inspect_images(tmp, set())[0]
            self.assertEqual(row['requested_modes'], ['all'])
            self.assertEqual(row['source_prompts'], ['请输入验证码文字'])
            path.with_suffix('.json').write_text(json.dumps(dict(meta, image_sha256='bad')))
            with self.assertRaises(ValueError):
                inspect_images(tmp, set())

    def test_all_filter_keeps_original_pixels(self):
        from colors import filter_color
        image = np.array([[[0, 0, 255], [0, 0, 0]]], np.uint8)
        result, present = filter_color(image, 'all')
        np.testing.assert_array_equal(result, image)
        self.assertTrue(present)

    def test_legacy_collector_black_question_is_all_but_explicit_black_is_black(self):
        try:
            from tax_captcha import requested_mode
        except ImportError:
            self.fail('Tax mode resolver is missing')
        self.assertEqual(requested_mode(dict(requested_colors=['black'])), 'all')
        self.assertEqual(requested_mode(dict(requested_colors=['black'], requested_modes=['black'])), 'black')

    def test_cli_accepts_prompt_and_refuses_ambiguous_inputs(self):
        from mps_predict import make_parser
        base = ['--model', '/m', '--color-config', '/c', '--image', '/i']
        args = make_parser().parse_args(base + ['--prompt', '请输入验证码文字'])
        self.assertEqual(args.prompt, '请输入验证码文字')
        with self.assertRaises(SystemExit):
            make_parser().parse_args(base + ['--prompt', '请输入验证码文字', '--target-color', 'black'])


if __name__ == '__main__':
    unittest.main()
