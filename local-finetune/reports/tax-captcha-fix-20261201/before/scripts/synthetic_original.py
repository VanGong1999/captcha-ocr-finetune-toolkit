"""Safe original-style synthesis. Never invokes the source generator main()."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'captcha-workspace/ticket-captcha'
sys.path.insert(0, str(PROJECT))
_original = importlib.import_module('src.helper.generate_captcha')
if Path(_original.assets_path).resolve() != (PROJECT / 'assets').resolve():
    raise ValueError('Unexpected original generator source package')
FONT_LATIN = PROJECT / 'assets/font/3D-1.ttf'
FONT_CHINESE = PROJECT / 'assets/font/SanJiJinSongJianTi-Xi-2.ttf'
VOCABULARY = PROJECT / 'assets/vocabulary.txt'
DICTIONARY = ROOT / 'vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt'
ALPHANUM = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
RGB_COLORS = {(0, 0, 0): 'black', (255, 0, 0): 'red', (0, 0, 255): 'blue', (255, 255, 0): 'yellow'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmap(path):
    with TTFont(path) as font:
        return {chr(k) for table in font['cmap'].tables if table.isUnicode() for k in table.cmap}


def filter_vocabulary(words, supported_font, supported_dictionary):
    kept, excluded = [], []
    for word in words:
        reasons = []
        if len(word) != 1:
            reasons.append('not_single_character')
        if word not in supported_font:
            reasons.append('missing_chinese_font_cmap')
        if word not in supported_dictionary:
            reasons.append('missing_official_ocr_dictionary')
        if reasons:
            excluded.append(dict(character=word, reasons=reasons))
        elif word not in kept:
            kept.append(word)
    return kept, excluded


def validate_latin(supported_font, supported_dictionary):
    bad = {c: [reason for condition, reason in [(c not in supported_font, 'missing_latin_font_cmap'), (c not in supported_dictionary, 'missing_official_ocr_dictionary')] if condition] for c in ALPHANUM}
    bad = {c: reasons for c, reasons in bad.items() if reasons}
    if bad:
        raise ValueError('Unsupported fixed Latin/digit alphabet: ' + json.dumps(bad))


def annotation_from_reference(reference, target):
    """Source renderer appends RGB tuples to the exact mutable label lists."""
    if target not in RGB_COLORS.values() or not reference:
        raise ValueError('Unknown target color or empty generator reference')
    if any(len(x) != 3 or len(x[0]) != 1 or tuple(x[2]) not in RGB_COLORS for x in reference):
        raise ValueError('Renderer did not append one supported RGB color per character')
    text = ''.join(x[0] for x in reference)
    colors = [RGB_COLORS[tuple(x[2])] for x in reference]
    return dict(text=text, colors=colors, target_color=target,
                answer=''.join(ch for ch, color in zip(text, colors) if color == target))


class OriginalStyleGenerator(_original.CaptchaGenerator):
    def __init__(self, supported_vocabulary):
        self._supported_vocabulary = list(supported_vocabulary)
        self._planned = None
        self.reference = None
        super().__init__(font_path=str(FONT_LATIN), font2_path=str(FONT_CHINESE), max_words=6, simple_mode=False)

    def _load_vocabulary(self):
        return list(self._supported_vocabulary)

    def _gen_label(self, ratio=.4, num=6):
        if self._planned is None or len(self._planned) != num:
            raise ValueError('Explicit character plan missing or length mismatch')
        # Keep this exact reference: super.draw_text_rotate appends RGB in-place.
        self.reference = [[ch, 0 if ch in ALPHANUM else 1] for ch in self._planned]
        return self.reference

    def render(self, text, seed):
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        self._planned = text
        image, source_map = super().gen_one(min_num=len(text), max_num=len(text))
        if any(len(x) != 3 for x in self.reference):
            raise ValueError('Original renderer did not append RGB colors')
        # Use the mutable reference as truth, source_map is a consistency check.
        present = sorted({RGB_COLORS[tuple(x[2])] for x in self.reference})
        target = random.choice(present)
        annotation = annotation_from_reference(self.reference, target)
        if source_map['text'] != annotation['text'] or any(source_map.get(c, '') != ''.join(ch for ch, col in zip(annotation['text'], annotation['colors']) if col == c) for c in RGB_COLORS.values()):
            raise ValueError('Captured per-character labels disagree with original renderer')
        return image.convert('RGB'), annotation


class UniquePixels:
    def __init__(self):
        self.seen = {}

    def add(self, pixel_sha, split):
        if pixel_sha in self.seen:
            raise ValueError(f'Duplicate pixels or split leakage: {self.seen[pixel_sha]} -> {split}: {pixel_sha}')
        self.seen[pixel_sha] = split


def derive_seed(seed, split, index):
    return int.from_bytes(hashlib.sha256(f'{seed}/{split}/{index}'.encode()).digest()[:8], 'big')


def plans(count, chinese, seed):
    """Fixed 40/60 allocation, independently shuffled cycles over ALL supported Chinese."""
    if not chinese:
        raise ValueError('No supported Chinese vocabulary')
    rng = random.Random(seed)
    mixed_count = round(count * .6)
    kinds = [True] * mixed_count + [False] * (count - mixed_count)
    rng.shuffle(kinds)
    cycle, cursor = [], 0
    result = []
    for mixed in kinds:
        chars = []
        if mixed:
            for _ in range(3):
                if cursor == len(cycle):
                    cycle = list(chinese)
                    rng.shuffle(cycle)
                    cursor = 0
                chars.append(cycle[cursor]); cursor += 1
        chars += [rng.choice(ALPHANUM) for _ in range(3 if mixed else 4)]
        result.append(''.join(chars))
    return result


def generate(out, train_count=2400, val_count=128, seed=20261202):
    out = Path(out)
    # Deliberately refuse existing output, preserving all previous experiments.
    out.mkdir(parents=True, exist_ok=False)
    (out / 'images').mkdir()
    started = time.time()
    source_files = dict(generator=Path(_original.__file__), latin_font=FONT_LATIN,
                        chinese_font=FONT_CHINESE, vocabulary=VOCABULARY,
                        official_ocr_dictionary=DICTIONARY, wrapper=Path(__file__).resolve())
    sources = {k: dict(path=str(p.resolve()), sha256=sha(p)) for k, p in source_files.items()}
    words = [x.strip() for x in VOCABULARY.read_text().splitlines() if x.strip()]
    dictionary = set(DICTIONARY.read_text().splitlines())
    supported, excluded = filter_vocabulary(words, cmap(FONT_CHINESE), dictionary)
    validate_latin(cmap(FONT_LATIN), dictionary)
    chinese = [c for c in supported if c not in ALPHANUM]
    generator = OriginalStyleGenerator(supported)
    unique = UniquePixels()
    manifest, frequencies, allocations = [], {}, {}
    for split, count in [('train', train_count), ('val', val_count)]:
        scheduled = plans(count, chinese, derive_seed(seed, split, 'plan'))
        counter = Counter(); split_rows = []
        for index, text in enumerate(scheduled):
            sample_seed = derive_seed(seed, split, index)
            image, annotation = generator.render(text, sample_seed)
            pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
            unique.add(pixel_sha, split)
            image_path = Path('images') / (pixel_sha + '.png')
            image.save(out / image_path)
            row = dict(id=pixel_sha, image=str(image_path), split=split, kind='synthetic',
                       status='synthesized', truth_status='synthesized', label_source='generator',
                       sample_seed=sample_seed, **annotation)
            manifest.append(row); split_rows.append(row); counter.update(text)
            if (index + 1) % 200 == 0:
                print(split, index + 1, '/', count, flush=True)
        (out / (split + '.txt')).write_text(''.join(r['image'] + '\t' + r['text'] + '\n' for r in split_rows))
        frequencies[split] = dict(sorted(counter.items()))
        allocations[split] = dict(samples=count, pure_alphanumeric_4=sum(len(x) == 4 for x in scheduled),
                                  chinese3_alphanumeric3_6=sum(len(x) == 6 for x in scheduled),
                                  supported_chinese=len(chinese), covered_chinese=sum(counter[c] > 0 for c in chinese),
                                  chinese_min_frequency=min(counter[c] for c in chinese), chinese_max_frequency=max(counter[c] for c in chinese))
        if round(count * .6) * 3 >= len(chinese) and any(counter[c] == 0 for c in chinese):
            raise ValueError('Chinese cycle failed to cover supported vocabulary')
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if any(sha(source_files[k]) != v['sha256'] for k, v in sources.items()):
        raise ValueError('An immutable generation input changed while synthesizing')
    provenance = dict(kind='synthetic', status='synthesized', label_source='original generator mutable per-character references',
                      seed=seed, sources=sources, original_vocabulary_count=len(words), supported_vocabulary_count=len(supported),
                      supported_chinese=chinese, excluded_characters=excluded, allocations=allocations,
                      ratio_policy='round(n*0.6) mixed six-character samples; remainder four alphanumeric; split128 rounds to77/51',
                      character_frequencies=frequencies, pixel_hash='SHA256 of RGB120x50 raw bytes; rejects any duplicate across or within splits',
                      target_policy='uniform random among colors present, matching source save_batch target semantics',
                      real_data_used_for_vocabulary=False, real_images_or_labels_read=False, test59_accessed=False,
                      rendering='unmodified original super().gen_one, original fonts, scale, rotation, river, noise, line and resize',
                      seconds=time.time() - started, manifest_sha256=sha(out / 'manifest.json'))
    (out / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    print(json.dumps(dict(output=str(out), allocations=allocations, excluded=excluded, seconds=provenance['seconds']), ensure_ascii=False, indent=2))
    return provenance


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);a.add_argument('--train',type=int,default=2400);a.add_argument('--val',type=int,default=128);a.add_argument('--seed',type=int,default=20261202);args=a.parse_args();generate(args.out,args.train,args.val,args.seed)

if __name__ == '__main__':
    main()
