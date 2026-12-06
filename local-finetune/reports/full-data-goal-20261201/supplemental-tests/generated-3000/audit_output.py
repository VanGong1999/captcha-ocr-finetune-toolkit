"""Read-only integrity audit. No model or generator imports; no accuracy evaluation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from PIL import Image
from fontTools.ttLib import TTFont

out, report_dir = map(Path, sys.argv[1:3])
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
policy_bytes = (report_dir / 'design-policy.json').read_bytes()
policy_sha = hashlib.sha256(policy_bytes).hexdigest()
policy = json.loads(policy_bytes)
assert (out / 'design-policy.json').read_bytes() == policy_bytes
for directory in (out, report_dir):
    assert (directory / 'design-policy.json.sha256').read_text() == policy_sha + '  design-policy.json\n'
assert policy['seed'] == 20261208
assert policy['counts'] == dict(colored_ascii4=600, colored_chinese3_ascii3=900,
                               black_chinese1_ascii3=750, black_chinese2_ascii2=750)
assert policy['requested_modes'] == ['ALL', 'R', 'B', 'Y']
assert policy['split'] == 'test' and policy['data_role'] == 'synthetic_stress_test'
assert policy['real_labels_read'] is False and policy['model_imports'] is False
provenance = json.loads((out / 'provenance.json').read_text())
assert provenance['design_policy_sha256'] == policy_sha
assert provenance['evaluation_performed'] is False and provenance['asset_registered'] is False
assert sha(out / 'manifest.json') == provenance['manifest_sha256']
assert provenance['source_bindings'] == policy['source_bindings']
for entry in policy['source_bindings'].values(): assert sha(entry['path']) == entry['sha256']
assert sha(report_dir / 'frozen-plan.json') == policy['frozen_plan_sha256']
plan = json.loads((report_dir / 'frozen-plan.json').read_text())
inventory_path = report_dir / 'source-image-inventory.json'
assert sha(inventory_path) == provenance['source_image_inventory_sha256']
inventory = json.loads(inventory_path.read_text())
old_pixels, decoded = set(), {}
for index, entry in enumerate(inventory):
    path = Path(entry['path']); assert sha(path) == entry['file_sha256']
    file_sha = entry['file_sha256']
    if file_sha not in decoded:
        with Image.open(path) as image:
            decoded[file_sha] = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
    assert decoded[file_sha] == entry['pixel_sha256']
    old_pixels.add(entry['pixel_sha256'])
    if (index + 1) % 10000 == 0: print('old images audited', index + 1, flush=True)
assert len(inventory) == provenance['old_image_paths']
assert len(old_pixels) == provenance['old_unique_pixel_hashes']
with TTFont(policy['source_bindings']['chinese_font']['path']) as font:
    font_chars = {chr(k) for table in font['cmap'].tables if table.isUnicode() for k in table.cmap}
public = [x.strip() for x in Path(policy['source_bindings']['public_vocabulary']['path']).read_text().splitlines() if x.strip()]
dictionary = set(Path(policy['source_bindings']['official_dictionary']['path']).read_text().splitlines())
ascii_chars = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
chinese = {c for c in public if len(c) == 1 and c not in ascii_chars and c in font_chars and c in dictionary}
assert len(chinese) == 3564 and set(policy['chinese_vocabulary']) == chinese
rows = json.loads((out / 'manifest.json').read_text()); assert len(rows) == len(plan) == 3000
strata, modes, freq, new_pixels = Counter(), Counter(), Counter(), set()
mode_targets = dict(ALL='all', R='red', B='blue', Y='yellow')
shapes = dict(colored_ascii4=(0, 4), colored_chinese3_ascii3=(3, 3),
              black_chinese1_ascii3=(1, 3), black_chinese2_ascii2=(2, 2))
for index, (row, planned) in enumerate(zip(rows, plan)):
    assert row['split'] == 'test' and row['data_role'] == 'synthetic_stress_test'
    assert row['kind'] == 'synthetic' and row['status'] == row['truth_status'] == 'synthesized'
    assert row['label_source'] == 'generator_mutable_rgb_reference'
    assert row['stratum'] == planned['stratum'] and row['text'] == planned['text']
    n, a = shapes[row['stratum']]; text = row['text']
    assert len(text) == n + a
    assert all(c in chinese for c in text[:n]) and all(c in ascii_chars for c in text[n:])
    assert len(row['colors']) == len(text) and set(row['colors']) <= {'black', 'red', 'blue', 'yellow'}
    render_seed = int.from_bytes(hashlib.sha256(f'20261208/render/{index}'.encode()).digest()[:8], 'big')
    question_seed = int.from_bytes(hashlib.sha256(f'20261208/question/{index}'.encode()).digest()[:8], 'big')
    assert row['render_seed'] == render_seed and row['question_seed'] == question_seed and render_seed != question_seed
    target = mode_targets[row['mode']]
    assert row['requested_modes'] == [row['mode']] and row['target_color'] == target
    present = [color for color in ('red', 'blue', 'yellow') if color in row['colors']]
    expected_target = random.Random(question_seed).choice(present) if present else 'all'
    assert target == expected_target
    if row['stratum'].startswith('black_'):
        assert row['colors'] == ['black'] * 4 and row['mode'] == 'ALL'
    if row['mode'] == 'ALL': assert set(row['colors']) == {'black'}
    answer = text if target == 'all' else ''.join(c for c, color in zip(text, row['colors']) if color == target)
    assert row['answer'] == answer and answer
    path = out / row['image']
    with Image.open(path) as image:
        assert image.mode == 'RGB' and image.size == (120, 50)
        pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
    assert pixel_sha == row['id'] and row['image'] == f'images/{pixel_sha}.png'
    assert pixel_sha not in new_pixels and pixel_sha not in old_pixels
    new_pixels.add(pixel_sha); strata[row['stratum']] += 1; modes[row['mode']] += 1
    freq.update(text[:n])
assert dict(strata) == policy['counts'] == provenance['strata']
assert sum(freq.values()) == 4950 and set(freq) == chinese
assert min(freq.values()) == 1 and max(freq.values()) == 2
assert dict(freq) == provenance['chinese_frequencies']
assert dict(modes) == provenance['modes']
assert len(list((out / 'images').glob('*.png'))) == 3000
assert set(modes) == {'ALL', 'R', 'B', 'Y'}
result = dict(audited_images=3000, strata=dict(strata), modes=dict(modes), seed=20261208,
              cjk_slots=4950, cjk_coverage=3564, cjk_frequency_range=[1, 2],
              unique_new_pixel_hashes=3000, old_image_paths_audited=len(inventory),
              old_unique_file_sha_decodes=len(decoded), old_unique_pixel_hashes=len(old_pixels),
              overlaps_with_old_pixels=0, source_and_old_image_bytes_unchanged=True,
              all_synthesized_test_role=True, all_question_seeds_and_answers_valid=True,
              design_policy_sha256=policy_sha, manifest_sha256=sha(out / 'manifest.json'),
              source_image_inventory_sha256=sha(inventory_path), accuracy_evaluation_performed=False,
              model_imports=False, real_labels_read=False)
(report_dir / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
