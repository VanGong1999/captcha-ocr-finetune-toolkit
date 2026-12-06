"""Controlled black four-character render variant; source generator is immutable.

Uses public vocabulary/font/dictionary only. Never calls original main, opens
real labels, registers assets, trains a model, or contacts a network.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import synthetic_original as base

BLACK = (0, 0, 0)


def is_chinese(character):
    return (isinstance(character, str) and len(character) == 1
            and ('\u3400' <= character <= '\u9fff' or '\U00020000' <= character <= '\U000323af'))


def supported_vocabulary():
    words = [line.strip() for line in base.VOCABULARY.read_text().splitlines() if line.strip()]
    dictionary = set(base.DICTIONARY.read_text().splitlines())
    supported, excluded = base.filter_vocabulary(words, base.cmap(base.FONT_CHINESE), dictionary)
    base.validate_latin(base.cmap(base.FONT_LATIN), dictionary)
    chinese = [c for c in supported if is_chinese(c)]
    if not chinese or any(c not in base.ALPHANUM and not is_chinese(c) for c in supported):
        raise ValueError('Public supported vocabulary contains unexpected non-Chinese tokens')
    return supported, chinese, excluded


def annotation_from_reference(reference):
    """Derive ALL truth only after renderer appends exactly one black RGB tuple."""
    if not reference or any(not isinstance(item, list) or len(item) != 3
                            or not isinstance(item[0], str) or len(item[0]) != 1
                            or item[0].isspace() or item[1] not in (0, 1)
                            or item[2] != BLACK for item in reference):
        raise ValueError('Missing/invalid mutable per-character black RGB references')
    text = ''.join(item[0] for item in reference)
    return dict(text=text, colors=['black'] * len(reference), target_color='all', answer=text)


def plans(count, chinese, seed):
    if (type(count) is not int or count < 1 or count % 2 or not chinese
            or any(not is_chinese(c) for c in chinese) or len(set(chinese)) != len(chinese)):
        raise ValueError('Require positive even count and unique supported Chinese characters')
    rng = random.Random(seed)
    kinds = [1] * (count // 2) + [2] * (count // 2)
    rng.shuffle(kinds)
    cycle, cursor, result = [], 0, []
    for n in kinds:
        chars = []
        for _ in range(n):
            if cursor == len(cycle):
                cycle = list(chinese); rng.shuffle(cycle); cursor = 0
            chars.append(cycle[cursor]); cursor += 1
        chars.extend(rng.choice(base.ALPHANUM) for _ in range(4 - n))
        result.append(''.join(chars))
    return result


class BlackChinese4Generator(base.OriginalStyleGenerator):
    def __init__(self, supported_vocabulary):
        super().__init__(supported_vocabulary)
        # Explicit four-cell geometry variant; font sizes and source scale unchanged.
        self.max_words = 4

    def draw_text_rotate(self, img, num, ratio=0.4):
        # Isolated copy of original geometry, reverse draw loop, rotation,
        # shift, compositing and RGB-reference mutation. Only palette changes.
        palette = [BLACK]
        label = self._gen_label(ratio=ratio, num=num)
        word_width = int(self.width / self.max_words * 0.9)
        start_x = word_width * (self.max_words - num) / 2
        for i in range(num):
            idx = num - 1 - i
            text, t = label[idx]
            img0 = Image.new('RGBA', img.size, (255, 255, 255, 0))
            draw0 = ImageDraw.Draw(img0, mode='RGBA')
            h, w = self.font.size, self.font.getlength(text)
            x = self.width / 2 - w / 2 * (1 + t)
            y = self.height / 2 - h / 2
            color = random.choice(palette)
            label[idx].append(color)
            draw0.text((x, y), text, color, font=self.font2 if t > 0 else self.font)
            img1 = img0.rotate(random.uniform(-50, 50), Image.BILINEAR, expand=False)
            shift_x = int(start_x + word_width / 2 - self.width / 2 + word_width * i)
            img2 = self.shift_image(img1, shift_x, random.randint(-6, 6))
            img.paste(Image.alpha_composite(img, img2))
        label_map = {}
        for text, _, color in label:
            if color != BLACK: raise ValueError('Nonblack renderer reference')
            label_map['black'] = label_map.get('black', '') + text
        label_map['text'] = ''.join(text for text, _, _ in label)
        return label_map

    def render(self, text, seed):
        chinese = [c for c in text if is_chinese(c)]
        n = len(chinese)
        if (len(text) != 4 or n not in (1, 2) or list(text[:n]) != chinese
                or any(c not in self._supported_vocabulary for c in text[:n])
                or any(c not in base.ALPHANUM for c in text[n:])):
            raise ValueError('Expected 1/2 supported Chinese prefix plus ASCII to four characters')
        random.seed(seed); np.random.seed(seed % (2 ** 32))
        self._planned = text
        image, source_map = base._original.CaptchaGenerator.gen_one(self, min_num=4, max_num=4)
        annotation = annotation_from_reference(self.reference)
        if (annotation['text'] != text or source_map != dict(black=text, text=text)
                or [item[1] for item in self.reference] != [1] * n + [0] * (4 - n)):
            raise ValueError('Renderer RGB reference/text/type map disagrees with plan')
        image = image.convert('RGB')
        if image.size != (120, 50) or np.ptp(np.asarray(image)) == 0:
            raise ValueError('Blank or invalid-size rendered image')
        return image, annotation


def generate(out, train_count=6000, val_count=256, seed=20261205):
    out = Path(out)
    if out.exists(): raise FileExistsError('Refusing existing output directory: ' + str(out))
    if any(type(n) is not int or n < 1 or n % 2 for n in (train_count, val_count)):
        raise ValueError('Both split counts must be positive even integers')
    files = dict(generator=Path(base._original.__file__), latin_font=base.FONT_LATIN,
                 chinese_font=base.FONT_CHINESE, vocabulary=base.VOCABULARY,
                 official_ocr_dictionary=base.DICTIONARY, original_wrapper=Path(base.__file__),
                 wrapper=Path(__file__).resolve())
    sources = {key: dict(path=str(path.resolve()), sha256=base.sha(path)) for key, path in files.items()}
    supported, chinese, excluded = supported_vocabulary()
    renderer = BlackChinese4Generator(supported)
    out.mkdir(parents=True, exist_ok=False); (out / 'images').mkdir()
    started = time.monotonic()
    registry = base.UniquePixels()
    rows, allocations, frequencies = [], {}, {}
    for split, count in [('train', train_count), ('val', val_count)]:
        scheduled = plans(count, chinese, base.derive_seed(seed, split, 'plan'))
        counter, split_rows = Counter(), []
        for index, text in enumerate(scheduled):
            sample_seed = base.derive_seed(seed, split, index)
            image, annotation = renderer.render(text, sample_seed)
            pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
            registry.add(pixel_sha, split)
            relative = Path('images') / (pixel_sha + '.png')
            image.save(out / relative)
            row = dict(id=pixel_sha, image=str(relative), split=split, kind='synthetic',
                       status='synthesized', truth_status='synthesized', label_source='generator',
                       sample_seed=sample_seed, **annotation)
            rows.append(row); split_rows.append(row); counter.update(text)
            if (index + 1) % 200 == 0: print(split, index + 1, '/', count, flush=True)
        (out / (split + '.txt')).write_text(''.join(row['image'] + '\t' + row['text'] + '\n' for row in split_rows))
        allocations[split] = dict(samples=count, chinese1_ascii3=sum(sum(is_chinese(c) for c in text) == 1 for text in scheduled),
                                  chinese2_ascii2=sum(sum(is_chinese(c) for c in text) == 2 for text in scheduled),
                                  supported_chinese=len(chinese), covered_chinese=sum(counter[c] > 0 for c in chinese),
                                  chinese_min_frequency=min(counter[c] for c in chinese), chinese_max_frequency=max(counter[c] for c in chinese))
        if count * 3 // 2 >= len(chinese) and any(counter[c] == 0 for c in chinese):
            raise ValueError('Chinese cycle failed full supported coverage')
        frequencies[split] = dict(sorted(counter.items()))
    (out / 'manifest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    if any(base.sha(files[key]) != entry['sha256'] for key, entry in sources.items()):
        raise ValueError('Immutable source changed while generating')
    provenance = dict(kind='synthetic', status='synthesized', variant='controlled-black-chinese4',
                      seed=seed, sources=sources, supported_chinese=chinese, excluded_characters=excluded,
                      allocations=allocations, character_frequencies=frequencies,
                      plan_policy='exact half one Chinese + three ASCII, half two Chinese + two ASCII; Chinese prefix; shuffled full-vocabulary cycles per independent split',
                      label_source='mutable per-character RGB references; all black; target all; answer full text',
                      rendering='controlled black palette plus max_words4 full-width geometry variant; original rotation/shift/composite loop copied locally; original inherited background/river/noise/line/fonts/120x50 resize; NOT byte-for-byte original renderer equivalence',
                      geometry=dict(max_words=4, previous_wrapper_max_words=6, scale=5, latin_font_size=200, chinese_font_size=150, word_width_scaled=135, output_size=[120, 50]),
                      real_data_used_for_vocabulary=False, real_images_or_labels_read=False,
                      real_val_or_test_read=False, test59_accessed=False,
                      split_seed_policy='SHA256(base seed/split/index), first 8 bytes big endian; separate plan seed by split',
                      pixel_hash='SHA256 RGB120x50 raw pixels; reject repeats within or across splits',
                      sources_unchanged=True, seconds=time.monotonic() - started,
                      manifest_sha256=base.sha(out / 'manifest.json'))
    (out / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    print(json.dumps(dict(output=str(out), seed=seed, allocations=allocations,
                          manifest_sha256=provenance['manifest_sha256'], seconds=provenance['seconds']), indent=2), flush=True)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train', type=int, default=6000)
    parser.add_argument('--val', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20261205)
    args = parser.parse_args(argv)
    generate(args.out, args.train, args.val, args.seed)


if __name__ == '__main__': main()
