"""Checks generator-label provenance, coverage, reproducibility and split integrity."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from collections import Counter
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from synthetic_original import (ALPHANUM, filter_vocabulary, validate_latin,
                                annotation_from_reference, plans, UniquePixels, generate)

class OriginalSyntheticTests(unittest.TestCase):
    def test_unsupported_font_and_dictionary_are_excluded_and_recorded(self):
        kept, excluded = filter_vocabulary(['中','文','䜣','Z','双'], {'中','文','Z'}, {'中','䜣','Z'})
        self.assertEqual(kept, ['中','Z'])
        reasons = {x['character']: x['reasons'] for x in excluded}
        self.assertIn('missing_official_ocr_dictionary', reasons['文'])
        self.assertIn('missing_chinese_font_cmap', reasons['䜣'])
        self.assertEqual(set(reasons['双']), {'missing_chinese_font_cmap','missing_official_ocr_dictionary'})
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            validate_latin(set(ALPHANUM)-{'A'}, set(ALPHANUM))
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            validate_latin(set(ALPHANUM), set(ALPHANUM)-{'9'})

    def test_renderer_reference_preserves_color_substring_order(self):
        ref = [['A',0],['中',1],['B',0],['9',0]]
        with self.assertRaises(ValueError):
            annotation_from_reference(ref,'red')
        for item, color in zip(ref,[(255,0,0),(0,0,255),(255,0,0),(255,0,0)]):
            item.append(color)
        record = annotation_from_reference(ref,'red')
        self.assertEqual(record['text'],'A中B9')
        self.assertEqual(record['answer'],'AB9')
        self.assertEqual(len(record['colors']), len(record['text']))
        ref[0][2]=(1,2,3)
        with self.assertRaises(ValueError):
            annotation_from_reference(ref,'red')

    def test_cycles_cover_entire_vocabulary_without_real_labels(self):
        chinese = list('中文汉字语文书')
        # Real source is deduplicated; use a unique independent toy vocabulary.
        chinese = list(dict.fromkeys(chinese))
        generated = plans(20,chinese,991)
        self.assertEqual(generated,plans(20,chinese,991))
        self.assertNotEqual(generated,plans(20,chinese,992))
        counts=Counter(c for text in generated for c in text if c in chinese)
        self.assertEqual(set(counts),set(chinese))
        self.assertLessEqual(max(counts.values())-min(counts.values()),1)
        for text in generated:
            if len(text)==6:
                self.assertTrue(all(c in chinese for c in text[:3]))
                self.assertTrue(all(c in ALPHANUM for c in text[3:]))
            else:self.assertTrue(all(c in ALPHANUM for c in text))

    def test_duplicate_pixels_are_rejected_within_and_across_splits(self):
        for original,next_split in [('train','train'),('train','val'),('val','train')]:
            registry=UniquePixels();registry.add('same-pixels',original)
            with self.assertRaisesRegex(ValueError,'Duplicate pixels or split leakage'):
                registry.add('same-pixels',next_split)

    def test_small_end_to_end_deterministic_pixels_labels_and_safe_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=Path(directory)/'a',Path(directory)/'b'
            generate(a,train_count=5,val_count=5,seed=7123)
            generate(b,train_count=5,val_count=5,seed=7123)
            self.assertEqual((a/'manifest.json').read_bytes(),(b/'manifest.json').read_bytes())
            rows=json.loads((a/'manifest.json').read_text());self.assertEqual(len(rows),10)
            seen=set()
            for row in rows:
                image=Image.open(a/row['image']).convert('RGB')
                self.assertEqual(row['id'],hashlib.sha256(image.tobytes()).hexdigest())
                self.assertNotIn(row['id'],seen);seen.add(row['id'])
                self.assertEqual(row['answer'],''.join(c for c,col in zip(row['text'],row['colors']) if col==row['target_color']))
                self.assertTrue(row['answer'])
                self.assertEqual(len(row['text']),len(row['colors']))
                self.assertEqual(row['status'],'synthesized')
                self.assertEqual(row['label_source'],'generator')
                self.assertEqual((a/row['image']).read_bytes(),(b/row['image']).read_bytes())
            before=(a/'manifest.json').read_bytes()
            with self.assertRaises(FileExistsError):generate(a,1,1,99)
            self.assertEqual(before,(a/'manifest.json').read_bytes())

if __name__ == '__main__':unittest.main()
