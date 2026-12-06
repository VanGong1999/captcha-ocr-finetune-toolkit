"""Exercise the controlled black variant without touching real labels or source main."""
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
import sys
import tempfile
import numpy as np
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class BlackChinese4Tests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('synthetic_black_chinese4'), 'black variant missing')
        self.m = __import__('synthetic_black_chinese4')

    def test_all_annotation_comes_from_exact_black_mutable_references(self):
        reference = [['中', 1, (0, 0, 0)], ['A', 0, (0, 0, 0)],
                     ['B', 0, (0, 0, 0)], ['9', 0, (0, 0, 0)]]
        self.assertEqual(self.m.annotation_from_reference(reference),
                         dict(text='中AB9', colors=['black'] * 4, target_color='all', answer='中AB9'))
        for bad in ([], [['中', 1]], [['中', 1, (255, 0, 0)]],
                    [[' ', 1, (0, 0, 0)]], [['AB', 0, (0, 0, 0)]]):
            with self.assertRaises(ValueError): self.m.annotation_from_reference(bad)

    def test_balanced6000_chinese_prefix_cycles_all_vocabulary_and_seed(self):
        chinese = list('中文汉字语书')
        texts = self.m.plans(6000, chinese, 20261205)
        self.assertEqual(texts, self.m.plans(6000, chinese, 20261205))
        self.assertNotEqual(texts, self.m.plans(6000, chinese, 20261206))
        allocations = Counter(sum(c in chinese for c in text) for text in texts)
        self.assertEqual(allocations, {1: 3000, 2: 3000})
        counts = Counter(c for text in texts for c in text if c in chinese)
        self.assertEqual(set(counts), set(chinese))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        for text in texts:
            n = sum(c in chinese for c in text)
            self.assertEqual(len(text), 4)
            self.assertTrue(all(c in chinese for c in text[:n]))
            self.assertTrue(all(c in self.m.base.ALPHANUM for c in text[n:]))
        for invalid in ([], ['A'], ['中', '中'], [' ']):
            with self.assertRaises(ValueError): self.m.plans(4, invalid, 1)

    def test_public_cmap_and_dictionary_filtering_and_missing_render_character(self):
        from synthetic_original import filter_vocabulary
        kept, excluded = filter_vocabulary(['中', '文', '䜣'], {'中', '文'}, {'中', '䜣'})
        self.assertEqual(kept, ['中'])
        self.assertEqual(len(excluded), 2)
        supported, chinese, _ = self.m.supported_vocabulary()
        self.assertEqual(len(chinese), 3564)
        self.assertIn('中', self.m.base.cmap(self.m.base.FONT_CHINESE))
        renderer = self.m.BlackChinese4Generator(supported)
        for text in ('', '    ', '中ABC?', '䜣ABC', 'AB中C', 'ABCD'):
            with self.assertRaises(ValueError): renderer.render(text, 1)
        image, annotation = renderer.render('中ABC', 12)
        self.assertEqual(image.size, (120, 50))
        self.assertGreater(len(np.unique(np.asarray(image).reshape(-1, 3), axis=0)), 10)
        self.assertEqual(annotation['answer'], '中ABC')
        self.assertEqual([item[2] for item in renderer.reference], [(0, 0, 0)] * 4)

    def test_four_full_width_cells_keep_original_fonts_and_mixed_types(self):
        supported, _, _ = self.m.supported_vocabulary()
        renderer = self.m.BlackChinese4Generator(supported)
        self.assertEqual(renderer.font.size, 200)
        self.assertEqual(renderer.font2.size, 150)
        for text, types in [('中ABC', [1, 0, 0, 0]), ('中文A9', [1, 1, 0, 0])]:
            with patch.object(renderer, 'shift_image', wraps=renderer.shift_image) as shifts:
                _, annotation = renderer.render(text, 123)
                self.assertEqual([call.args[1] for call in shifts.call_args_list], [-232, -97, 37, 172])
                self.assertEqual([item[1] for item in renderer.reference], types)
                self.assertEqual(annotation['text'], text)

    def test_duplicate_pixels_defense_within_and_across_split(self):
        for split in ('train', 'val'):
            registry = self.m.base.UniquePixels(); registry.add('same', 'train')
            with self.assertRaises(ValueError): registry.add('same', split)

    def test_real_small_images_deterministic_labels_no_main_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            with patch.object(self.m.base._original, 'main', side_effect=AssertionError('destructive original main called')):
                self.m.generate(a, 4, 4, 119)
                self.m.generate(b, 4, 4, 119)
            self.assertEqual((a / 'manifest.json').read_bytes(), (b / 'manifest.json').read_bytes())
            rows = json.loads((a / 'manifest.json').read_text())
            self.assertEqual(len(rows), 8)
            ids = set()
            for row in rows:
                self.assertEqual(row['status'], 'synthesized')
                self.assertEqual(row['truth_status'], 'synthesized')
                self.assertEqual(row['target_color'], 'all')
                self.assertEqual(row['answer'], row['text'])
                self.assertEqual(row['colors'], ['black'] * 4)
                with Image.open(a / row['image']) as image:
                    self.assertEqual(image.size, (120, 50))
                    self.assertEqual(hashlib.sha256(image.convert('RGB').tobytes()).hexdigest(), row['id'])
                self.assertNotIn(row['id'], ids); ids.add(row['id'])
                self.assertEqual((a / row['image']).read_bytes(), (b / row['image']).read_bytes())
            before = (a / 'manifest.json').read_bytes()
            with self.assertRaises(FileExistsError): self.m.generate(a, 4, 4, 8)
            self.assertEqual((a / 'manifest.json').read_bytes(), before)
            provenance = json.loads((a / 'provenance.json').read_text())
            self.assertFalse(provenance['real_images_or_labels_read'])
            self.assertEqual(provenance['variant'], 'controlled-black-chinese4')
            self.assertEqual(set(provenance['allocations']), {'train', 'val'})


if __name__ == '__main__': unittest.main()
