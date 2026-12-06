"""Freeze a synthetic stress TEST before rendering; never import/evaluate models."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import time
from PIL import Image

import synthetic_original as original
import synthetic_black_chinese4 as black4

COUNTS = dict(colored_ascii4=600, colored_chinese3_ascii3=900,
              black_chinese1_ascii3=750, black_chinese2_ascii2=750)
SHAPES = dict(colored_ascii4=(0, 4), colored_chinese3_ascii3=(3, 3),
              black_chinese1_ascii3=(1, 3), black_chinese2_ascii2=(2, 2))
MODES = dict(red='R', blue='B', yellow='Y', all='ALL')
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def derive_seed(seed, domain, index):
    return int.from_bytes(hashlib.sha256(f'{seed}/{domain}/{index}'.encode()).digest()[:8], 'big')


def make_plan(chinese, seed, counts=None):
    counts = dict(COUNTS if counts is None else counts)
    if (set(counts) != set(COUNTS) or any(type(n) is not int or n < 1 for n in counts.values())
            or not chinese or len(set(chinese)) != len(chinese)
            or any(not black4.is_chinese(c) for c in chinese)):
        raise ValueError('Invalid strata counts or unique supported Chinese vocabulary')
    rng = random.Random(derive_seed(seed, 'plan', 'all'))
    cycle, cursor, result = [], 0, []
    for stratum in COUNTS:
        chinese_n, ascii_n = SHAPES[stratum]
        for _ in range(counts[stratum]):
            chars = []
            for _ in range(chinese_n):
                if cursor == len(cycle):
                    cycle = list(chinese); rng.shuffle(cycle); cursor = 0
                chars.append(cycle[cursor]); cursor += 1
            chars.extend(rng.choice(original.ALPHANUM) for _ in range(ascii_n))
            result.append(dict(stratum=stratum, text=''.join(chars)))
    rng.shuffle(result)
    return result


def question_from_reference(reference, seed, black):
    if (not reference or any(not isinstance(item, list) or len(item) != 3
                            or not isinstance(item[0], str) or len(item[0]) != 1 or item[0].isspace()
                            or item[1] not in (0, 1) or not isinstance(item[2], tuple)
                            or item[2] not in original.RGB_COLORS for item in reference)):
        raise ValueError('Invalid renderer mutable RGB references')
    text = ''.join(item[0] for item in reference)
    colors = [original.RGB_COLORS[item[2]] for item in reference]
    if black and any(color != 'black' for color in colors):
        raise ValueError('Black stratum renderer emitted a nonblack character')
    present = [color for color in ('red', 'blue', 'yellow') if color in colors]
    target = random.Random(seed).choice(present) if present else 'all'
    mode = MODES[target]
    answer = text if target == 'all' else ''.join(c for c, color in zip(text, colors) if color == target)
    return dict(text=text, colors=colors, mode=mode, target_color=target,
                requested_modes=[target], answer=answer)


def image_paths(roots, excluded_output):
    seen_dirs, paths = set(), set()
    for root in roots:
        root = Path(root).resolve()
        if not root.is_dir(): raise ValueError('Missing exclusion image root: ' + str(root))
        for directory, subdirs, names in os.walk(root, followlinks=True):
            actual = Path(directory).resolve()
            if actual in seen_dirs or actual == excluded_output or excluded_output in actual.parents:
                subdirs[:] = []; continue
            seen_dirs.add(actual)
            for name in names:
                path = actual / name
                if path.suffix.lower() in IMAGE_SUFFIXES: paths.add(path.resolve())
    return sorted(paths)


def inventory_images(roots, out):
    inventory, by_file_hash = [], {}
    for index, path in enumerate(image_paths(roots, out)):
        content = path.read_bytes(); file_sha = digest_bytes(content)
        if file_sha not in by_file_hash:
            with Image.open(io.BytesIO(content)) as image:
                rgb = image.convert('RGB')
                by_file_hash[file_sha] = digest_bytes(rgb.tobytes())
        inventory.append(dict(path=str(path), file_sha256=file_sha, pixel_sha256=by_file_hash[file_sha]))
        if (index + 1) % 10000 == 0: print('old image inventory', index + 1, flush=True)
    return inventory


def generate(out, report_dir, exclude_image_roots, seed=20261208, counts=None):
    started = time.monotonic()
    out, report_dir = Path(out).resolve(), Path(report_dir).resolve()
    policy_path = report_dir / 'design-policy.json'
    if out.exists() or policy_path.exists() or Path(str(policy_path) + '.sha256').exists():
        raise FileExistsError('Refusing reused output or previously frozen design policy')
    roots = sorted({str(Path(root).resolve()) for root in exclude_image_roots})
    if any(not Path(root).is_dir() for root in roots): raise ValueError('Missing exclusion image root')
    supported, chinese, excluded = black4.supported_vocabulary()
    plan = make_plan(chinese, seed, counts)
    files = dict(original_generator=Path(original._original.__file__),
                 original_wrapper=Path(original.__file__), black4_wrapper=Path(black4.__file__),
                 builder=Path(__file__), latin_font=original.FONT_LATIN, chinese_font=original.FONT_CHINESE,
                 public_vocabulary=original.VOCABULARY, official_dictionary=original.DICTIONARY)
    sources = {key: dict(path=str(path.resolve()), sha256=original.sha(path)) for key, path in files.items()}
    policy = dict(schema='supplemental-synthetic-test-design-v1', seed=seed,
                  split='test', data_role='synthetic_stress_test', status='synthesized',
                  counts=dict(COUNTS if counts is None else counts), requested_modes=['all', 'red', 'blue', 'yellow'],
                  mode_codes=['ALL', 'R', 'B', 'Y'],
                  source_bindings=sources, exclusion_image_roots=roots,
                  frozen_plan_sha256=digest_bytes(encoded(plan)),
                  chinese_vocabulary=chinese, excluded_public_characters=excluded,
                  chinese_selection='one independently shuffled public-font/dictionary vocabulary cycle shared across all strata; no real labels',
                  seed_policy='SHA256(seed/domain/index) first 8 bytes big-endian; domains plan/render/question separate',
                  question_policy='colored: uniform among actually present red/blue/yellow; ALL only if allblack; black4: ALL',
                  purpose='Untouched synthetic stress TEST; do not train, tune, select, or evaluate until final checkpoint and pipeline are locked.',
                  limitations='Same-font/same-render-engine synthetic stress test; cannot replace official-site independent real testing; 3000 high scores do not imply official-site 95%.',
                  real_labels_read=False, model_imports=False, evaluation_performed=False,
                  renderer_policy='reuse frozen OriginalStyleGenerator/BlackChinese4Generator.render APIs; no renderer changes or model filtering',
                  old_data_policy='image paths and bytes only, all prior pixel collisions rejected; old labels never read')
    # Exclusive freeze precedes inventory or image generation. It is never rewritten.
    report_dir.mkdir(parents=True, exist_ok=True)
    with policy_path.open('xb') as stream: stream.write(encoded(policy))
    policy_sha = original.sha(policy_path)
    with Path(str(policy_path) + '.sha256').open('x') as stream:
        stream.write(policy_sha + '  design-policy.json\n')
    out.mkdir(parents=True, exist_ok=False); (out / 'images').mkdir()
    (out / 'design-policy.json').write_bytes(policy_path.read_bytes())
    (out / 'design-policy.json.sha256').write_text(policy_sha + '  design-policy.json\n')
    (report_dir / 'frozen-plan.json').write_bytes(encoded(plan))
    inventory = inventory_images(roots, out)
    inventory_path = report_dir / 'source-image-inventory.json'
    with inventory_path.open('xb') as stream: stream.write(encoded(inventory))
    inventory_sha = original.sha(inventory_path)
    old_pixels = {entry['pixel_sha256'] for entry in inventory}
    colored_renderer = original.OriginalStyleGenerator(supported)
    black_renderer = black4.BlackChinese4Generator(supported)
    unique = original.UniquePixels()
    rows, frequencies = [], Counter()
    for index, item in enumerate(plan):
        black = item['stratum'].startswith('black_')
        renderer = black_renderer if black else colored_renderer
        render_seed = derive_seed(seed, 'render', index)
        question_seed = derive_seed(seed, 'question', index)
        image, rendered = renderer.render(item['text'], render_seed)
        annotation = question_from_reference(renderer.reference, question_seed, black)
        if rendered['text'] != annotation['text'] or rendered['colors'] != annotation['colors']:
            raise ValueError('Mutable reference disagrees with renderer annotation')
        if image.mode != 'RGB' or image.size != (120, 50): raise ValueError('Invalid image geometry')
        pixel_sha = digest_bytes(image.tobytes())
        if pixel_sha in old_pixels: raise ValueError('Candidate collides with old source pixels')
        unique.add(pixel_sha, 'test')
        relative = 'images/' + pixel_sha + '.png'; image.save(out / relative)
        row = dict(id=pixel_sha, image=relative, split='test', kind='synthetic',
                   status='synthesized', truth_status='synthesized', data_role='synthetic_stress_test',
                   label_source='generator_mutable_rgb_reference', stratum=item['stratum'],
                   render_seed=render_seed, question_seed=question_seed, **annotation)
        rows.append(row); frequencies.update(c for c in annotation['text'] if c in chinese)
        if (index + 1) % 200 == 0: print('rendered', index + 1, '/', len(plan), flush=True)
    cjk_slots = sum(SHAPES[item['stratum']][0] for item in plan)
    if cjk_slots >= len(chinese) and set(frequencies) != set(chinese): raise ValueError('Incomplete public Chinese coverage')
    if any(original.sha(path) != sources[key]['sha256'] for key, path in files.items()):
        raise ValueError('Frozen code/font/vocabulary source changed')
    if any(original.sha(entry['path']) != entry['file_sha256'] for entry in inventory):
        raise ValueError('Prior image bytes changed during generation')
    if original.sha(policy_path) != policy_sha: raise ValueError('Frozen design changed')
    (out / 'manifest.json').write_bytes(encoded(rows))
    provenance = dict(schema='supplemental-synthetic-test-v1', seed=seed, data_role='synthetic_stress_test',
                      design_policy_sha256=policy_sha, source_image_inventory_sha256=inventory_sha,
                      source_image_inventory_path=str(inventory_path), exclusion_image_roots=roots,
                      old_image_paths=len(inventory), old_unique_pixel_hashes=len(old_pixels),
                      source_bindings=sources, all_sources_and_prior_images_unchanged=True,
                      strata=dict(Counter(row['stratum'] for row in rows)), modes=dict(Counter(row['mode'] for row in rows)),
                      images=len(rows), unique_pixel_hashes=len(unique.seen), chinese_slots=cjk_slots,
                      chinese_coverage=len(frequencies), chinese_frequencies=dict(sorted(frequencies.items())),
                      manifest_sha256=original.sha(out / 'manifest.json'), real_labels_read=False,
                      model_imports=False, evaluation_performed=False, asset_registered=False,
                      seconds=time.monotonic() - started)
    (out / 'provenance.json').write_bytes(encoded(provenance))
    (out / 'README.md').write_text('# 独立合成压力测试（未评估）\n\n同字体/渲染引擎的合成压力测试，不能代替官网真实独立测试，3000高分不意味着官网95%。\n\n所有标签均为 synthesized，由 renderer 可变逐字RGB引用生成；未读取真实标签、未训练、未推理、未做模型筛选。不得挪作训练/调参；最终checkpoint及pipeline锁定后才可使用。未复用旧VAL图；完整分层、独立seed和来源SHA在冻结design-policy及provenance中。\n')
    (report_dir / 'generation-result.json').write_bytes(encoded(provenance))
    print(json.dumps({key: provenance[key] for key in ('images', 'strata', 'modes', 'chinese_slots', 'chinese_coverage', 'old_image_paths', 'manifest_sha256', 'seconds')}, indent=2), flush=True)
    return provenance


def canonicalize_rows(rows):
    """Correct schema only; derive truth using the real shared canonical API."""
    from full_data_eval_core import canonical_record
    result = []
    for row in rows:
        target = row['target_color']
        if target not in MODES or row['mode'] != MODES[target]:
            raise ValueError('Display mode/target_color mismatch')
        if row['requested_modes'] not in ([row['mode']], [target]):
            raise ValueError('Unexpected requested_modes in parent schema')
        fixed = deepcopy(row)
        fixed['requested_modes'] = [target]
        canonical = canonical_record(fixed)
        if canonical['target_mode'] != target or canonical['truth_answer'] != row['answer']:
            raise ValueError('Shared canonical truth disagrees with stored synthetic answer')
        result.append(fixed)
    return result


def correct_schema(parent, out, report_dir, parent_builder_snapshot):
    """Copy the SAME samples and image bytes; never render, infer, or evaluate."""
    started = time.monotonic()
    parent, out, report_dir = map(lambda path: Path(path).resolve(), (parent, out, report_dir))
    snapshot = Path(parent_builder_snapshot).resolve()
    correction_path = report_dir / 'schema-correction-policy.json'
    if out.exists() or correction_path.exists() or Path(str(correction_path) + '.sha256').exists():
        raise FileExistsError('Refusing existing corrected output or frozen correction policy')
    if parent == out or parent in out.parents or out in parent.parents:
        raise ValueError('Correction output must be independent of parent')
    parent_files = {str(path.relative_to(parent)): original.sha(path)
                    for path in sorted(parent.rglob('*')) if path.is_file()}
    parent_policy = json.loads((parent / 'design-policy.json').read_text())
    parent_provenance = json.loads((parent / 'provenance.json').read_text())
    parent_rows = json.loads((parent / 'manifest.json').read_text())
    parent_manifest_sha = original.sha(parent / 'manifest.json')
    if parent_manifest_sha != parent_provenance['manifest_sha256']:
        raise ValueError('Parent manifest digest mismatch')
    policy_sha = original.sha(parent / 'design-policy.json')
    if policy_sha != parent_provenance['design_policy_sha256']:
        raise ValueError('Parent frozen design digest mismatch')
    if (parent / 'design-policy.json.sha256').read_text() != policy_sha + '  design-policy.json\n':
        raise ValueError('Parent frozen design sidecar mismatch')
    snapshot_sha = original.sha(snapshot)
    if snapshot_sha != parent_policy['source_bindings']['builder']['sha256']:
        raise ValueError('Old builder snapshot differs from frozen parent builder')
    for key, entry in parent_policy['source_bindings'].items():
        if key != 'builder' and original.sha(entry['path']) != entry['sha256']:
            raise ValueError('Frozen renderer/font/vocabulary source changed: ' + key)
    rows = canonicalize_rows(parent_rows)
    if any(row.get('split') != 'test' or row.get('data_role') != 'synthetic_stress_test'
           or row.get('status') != 'synthesized' or row.get('truth_status') != 'synthesized' for row in rows):
        raise ValueError('Parent rows must remain synthesized stress TEST')
    builder_sha = original.sha(Path(__file__))
    correction = dict(schema='supplemental-schema-correction-v2', parent_directory=str(parent),
                      parent_manifest_sha256=parent_manifest_sha, parent_design_policy_sha256=policy_sha,
                      parent_provenance_sha256=original.sha(parent / 'provenance.json'),
                      old_builder_snapshot=dict(path=str(snapshot), sha256=snapshot_sha),
                      new_builder=dict(path=str(Path(__file__).resolve()), sha256=builder_sha),
                      changed_fields=['requested_modes'], canonical_modes=['all', 'red', 'blue', 'yellow'],
                      mode_codes=['ALL', 'R', 'B', 'Y'], seed=parent_policy['seed'],
                      sample_relationship='Same 3000 samples; NOT 3000 additional samples; no new seed or rendering.',
                      image_bytes_ids_truth_strata_modes_seeds_unchanged=True,
                      parent_design_preserved_as_historical_evidence=True,
                      accuracy_evaluation_performed=False, rendering_performed=False, model_imports=False)
    report_dir.mkdir(parents=True, exist_ok=True)
    with correction_path.open('xb') as stream: stream.write(encoded(correction))
    correction_sha = original.sha(correction_path)
    with Path(str(correction_path) + '.sha256').open('x') as stream:
        stream.write(correction_sha + '  schema-correction-policy.json\n')
    out.mkdir(parents=True, exist_ok=False)
    # Copy all parent evidence/images verbatim; only manifest, provenance and
    # README are replaced with the explicit corrected lineage below.
    for name in parent_files:
        if name in ('manifest.json', 'provenance.json', 'README.md'): continue
        target = out / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / name, target)
        if original.sha(target) != parent_files[name]: raise ValueError('Copied bytes mismatch: ' + name)
    (out / 'parent-provenance.json').write_bytes((parent / 'provenance.json').read_bytes())
    (out / 'schema-correction-policy.json').write_bytes(correction_path.read_bytes())
    (out / 'schema-correction-policy.json.sha256').write_text(correction_sha + '  schema-correction-policy.json\n')
    (out / 'manifest.json').write_bytes(encoded(rows))
    sources = deepcopy(parent_policy['source_bindings'])
    sources['builder'] = correction['new_builder']
    sources['parent_builder_snapshot'] = correction['old_builder_snapshot']
    provenance = deepcopy(parent_provenance)
    provenance.update(schema='supplemental-synthetic-test-canonical-v2',
                      manifest_sha256=original.sha(out / 'manifest.json'), source_bindings=sources,
                      parent_directory=str(parent), parent_manifest_sha256=parent_manifest_sha,
                      parent_provenance_sha256=original.sha(parent / 'provenance.json'),
                      schema_correction_policy_sha256=correction_sha,
                      sample_relationship=correction['sample_relationship'],
                      canonical_requested_modes=['all', 'red', 'blue', 'yellow'],
                      new_samples_added=0, images_rerendered=0, inference_runs=0,
                      evaluation_performed=False, asset_registered=False,
                      parent_generation_seconds=parent_provenance.get('seconds'),
                      seconds=time.monotonic() - started,
                      canonical_record_rows_verified=len(rows))
    (out / 'provenance.json').write_bytes(encoded(provenance))
    (out / 'README.md').write_text('# canonical v2：同3000张合成压力测试（未评估）\n\n本目录与v1是同3000样例，不是新增3000；图片bytes、ID、文字、逐字颜色、答案、分层、显示mode及seed全部不变。仅requested_modes改为共享接口要求的all/red/blue/yellow。父design-policy原样保留作为历史冻结证据，修正方案另见schema-correction-policy；旧builder精确快照有SHA绑定。\n\n同字体/渲染引擎的合成压力测试，不能代替官网真实独立测试，3000高分不意味着官网95%。未重渲染、未训练、未推理、未做准确率评估。最终checkpoint和pipeline锁定前不得用于调参或选择。\n')
    after = {str(path.relative_to(parent)): original.sha(path)
             for path in sorted(parent.rglob('*')) if path.is_file()}
    if parent_files != after: raise ValueError('Immutable parent files changed')
    (report_dir / 'correction-result.json').write_bytes(encoded(provenance))
    print(json.dumps(dict(rows=len(rows), parent_manifest_sha256=parent_manifest_sha,
                          manifest_sha256=provenance['manifest_sha256'],
                          correction_policy_sha256=correction_sha,
                          parent_files_unchanged=True, images_rerendered=0, new_samples_added=0), indent=2))
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--exclude-image-root', type=Path, action='append', default=[])
    parser.add_argument('--correct-from', type=Path)
    parser.add_argument('--parent-builder-snapshot', type=Path)
    parser.add_argument('--seed', type=int, default=20261208)
    args = parser.parse_args(argv)
    if args.correct_from:
        if not args.parent_builder_snapshot: parser.error('correction requires --parent-builder-snapshot')
        correct_schema(args.correct_from, args.out, args.report_dir, args.parent_builder_snapshot)
    else:
        if not args.exclude_image_root: parser.error('generation requires --exclude-image-root')
        generate(args.out, args.report_dir, args.exclude_image_root, args.seed)


if __name__ == '__main__': main()
