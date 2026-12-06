"""Known labels for pipeline validation; never presented as real-world accuracy."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

PALETTE = {'black': (32, 32, 32), 'red': (205, 30, 40),
           'blue': (30, 65, 205), 'yellow': (205, 170, 15)}


def generate(output, font_path, dictionary, train_count=512, val_count=64):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    shutil.copy2(font_path, output / 'font.ttf')
    cmap = TTFont(str(font_path)).getBestCmap()
    vocab = set(Path(dictionary).read_text().splitlines())
    alphabet = [c for c in '税务发票查验天地人民中国北京上海广州深圳金额年月日大小东西南北一二三四五六七八九十零0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ' if ord(c) in cmap and c in vocab]
    if len(alphabet) < 40:
        raise ValueError('font/dictionary coverage insufficient')
    records = []
    used_texts = set()
    for split, count, seed in [('train', train_count, 61130), ('val', val_count, 61131)]:
        rng = random.Random(seed)
        lines = []
        for i in range(count):
            text = ''.join(rng.choices(alphabet, k=rng.randint(4, 6)))
            while text in used_texts:
                text = ''.join(rng.choices(alphabet, k=rng.randint(4, 6)))
            used_texts.add(text)
            colors = rng.choices(list(PALETTE), k=len(text))
            image = Image.new('RGB', (120, 50), (250, 250, 247))
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype(str(output / 'font.ttf'), rng.randint(19, 23))
            for j, (char, color) in enumerate(zip(text, colors)):
                x = 3 + j * (112 / len(text))
                draw.text((x, rng.randint(9, 17)), char, fill=PALETTE[color], font=font,
                          stroke_width=0, anchor='lt')
            for _ in range(rng.randint(5, 30)):
                draw.point((rng.randrange(120), rng.randrange(50)), fill=(180, 180, 180))
            if rng.random() < .4:
                draw.line((0, rng.randrange(50), 119, rng.randrange(50)), fill=(160, 170, 170), width=1)
            filename = f'images/{split}-{i:06d}.png'
            image.save(output / filename)
            target = rng.choice(colors)
            record = dict(image=filename, split=split, text=text, colors=colors,
                          target_color=target, answer=''.join(c for c, col in zip(text, colors) if col == target),
                          truth_status='synthetic_known', seed=seed,
                          sha256=hashlib.sha256((output / filename).read_bytes()).hexdigest())
            records.append(record)
            lines.append(f'{filename}\t{text}\n')
        (output / f'{split}.txt').write_text(''.join(lines))
    (output / 'manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    (output / 'provenance.json').write_text(json.dumps(dict(
        purpose='synthetic pipeline validation and warm start, not real accuracy',
        train=train_count, val=val_count, alphabet=''.join(alphabet),
        font_sha256=hashlib.sha256((output / 'font.ttf').read_bytes()).hexdigest()), ensure_ascii=False, indent=2))
    # Visual QA sheet includes the exact labels used in training.
    sheet = Image.new('RGB', (720, 90 * 8), 'white')
    painter = ImageDraw.Draw(sheet)
    label_font = ImageFont.truetype(str(output / 'font.ttf'), 17)
    for i, row in enumerate(records[:24]):
        x, y = (i % 3) * 240, (i // 3) * 90
        sheet.paste(Image.open(output / row['image']).resize((192, 60)), (x, y))
        painter.text((x + 2, y + 63), row['text'], font=label_font, fill='black')
    sheet.save(output / 'contact-sheet.png')
    print(json.dumps(dict(train=train_count, val=val_count, alphabet=len(alphabet))))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--font', type=Path, required=True)
    p.add_argument('--dict', type=Path, required=True)
    p.add_argument('--train', type=int, default=512)
    p.add_argument('--val', type=int, default=64)
    a = p.parse_args()
    generate(a.output, a.font, a.dict, a.train, a.val)
