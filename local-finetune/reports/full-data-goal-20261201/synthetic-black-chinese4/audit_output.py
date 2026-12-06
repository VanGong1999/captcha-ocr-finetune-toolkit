"""Independent read-only audit of generated synthetic files; no model imports."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image
from fontTools.ttLib import TTFont

out = Path(sys.argv[1])
report = Path(sys.argv[2])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
provenance = json.loads((out / 'provenance.json').read_text())
rows = json.loads((out / 'manifest.json').read_text())
assert provenance['seed'] == 20261205
assert provenance['variant'] == 'controlled-black-chinese4'
assert provenance['geometry'] == dict(max_words=4, previous_wrapper_max_words=6, scale=5,
                                     latin_font_size=200, chinese_font_size=150,
                                     word_width_scaled=135, output_size=[120, 50])
assert provenance['real_images_or_labels_read'] is False
assert provenance['real_val_or_test_read'] is False
assert sha(out / 'manifest.json') == provenance['manifest_sha256']
for entry in provenance['sources'].values():
    assert sha(entry['path']) == entry['sha256'], entry['path']
with TTFont(provenance['sources']['chinese_font']['path']) as font:
    font_chars = {chr(code) for table in font['cmap'].tables if table.isUnicode() for code in table.cmap}
public = [word.strip() for word in Path(provenance['sources']['vocabulary']['path']).read_text().splitlines() if word.strip()]
dictionary = set(Path(provenance['sources']['official_ocr_dictionary']['path']).read_text().splitlines())
ascii_chars = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
chinese = {word for word in public if len(word) == 1 and word not in ascii_chars
           and word in font_chars and word in dictionary}
assert len(chinese) == 3564
assert chinese == set(provenance['supported_chinese'])
assert len(rows) == 6256
seen = set(); text_counts = Counter(); counts = Counter(); freq = {'train': Counter(), 'val': Counter()}
for index, row in enumerate(rows):
    split = row['split']
    assert split in ('train', 'val')
    assert row['kind'] == 'synthetic'
    assert row['status'] == row['truth_status'] == 'synthesized'
    text = row['text']; assert len(text) == 4
    n = sum(char in chinese for char in text)
    assert n in (1, 2)
    assert all(char in chinese for char in text[:n])
    assert all(char in ascii_chars for char in text[n:])
    assert row['colors'] == ['black'] * 4
    assert row['target_color'] == 'all' and row['answer'] == text
    assert row['label_source'] == 'generator'
    local_index = counts[split]
    want_seed = int.from_bytes(hashlib.sha256(f'20261205/{split}/{local_index}'.encode()).digest()[:8], 'big')
    assert row['sample_seed'] == want_seed
    with Image.open(out / row['image']) as image:
        assert image.mode == 'RGB' and image.size == (120, 50)
        pixels = image.tobytes()
    pixel_sha = hashlib.sha256(pixels).hexdigest()
    assert pixel_sha == row['id']
    assert row['image'] == f'images/{pixel_sha}.png'
    assert pixel_sha not in seen, 'duplicate pixels within/across split'
    seen.add(pixel_sha); counts[split] += 1; text_counts[(split, n)] += 1; freq[split].update(text)
    if (index + 1) % 1000 == 0: print('audited', index + 1, flush=True)
assert counts == {'train': 6000, 'val': 256}
assert text_counts == {('train', 1): 3000, ('train', 2): 3000, ('val', 1): 128, ('val', 2): 128}
assert all(freq['train'][char] > 0 for char in chinese)
assert min(freq['train'][char] for char in chinese) == 2
assert max(freq['train'][char] for char in chinese) == 3
for split in ('train', 'val'):
    assert dict(freq[split]) == provenance['character_frequencies'][split]
    expected = ''.join(row['image'] + '\t' + row['text'] + '\n' for row in rows if row['split'] == split)
    assert (out / (split + '.txt')).read_text() == expected
assert len(list((out / 'images').glob('*.png'))) == 6256
result = dict(output=str(out.resolve()), audited_images=len(rows), unique_pixel_hashes=len(seen),
              split_counts=dict(counts), allocations={split: {str(n): text_counts[(split, n)] for n in (1, 2)} for split in ('train', 'val')},
              source_sha_unchanged=True, manifest_sha256=sha(out / 'manifest.json'),
              train_chinese_coverage=len({c for c in chinese if freq['train'][c]}),
              train_chinese_frequency_range=[min(freq['train'][c] for c in chinese), max(freq['train'][c] for c in chinese)],
              synthetic_val_chinese_coverage=len({c for c in chinese if freq['val'][c]}),
              all_full_answers_valid=True, all_status_synthesized=True,
              no_models_imported=True, real_data_read=False, registered=False)
report.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
