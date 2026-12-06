"""Build optional TRAIN-only target masks from a frozen, reviewed export.

No training/inference code is imported. TEST annotations are never JSON-decoded:
only TEST original images participate in decoded-pixel leakage protection.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil

import cv2

from colors import filter_color, THRESHOLDS
from tax_captcha import answer_for, requested_mode


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def pixel_digest(image):
    header = json.dumps([list(image.shape), str(image.dtype)], separators=(',', ':')).encode()
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def build(source, output, report_dir, proposals):
    source, output, report_dir, proposals = map(lambda p: Path(p).resolve(), (source, output, report_dir, proposals))
    for destination in (output, report_dir):
        if destination.exists():
            raise FileExistsError(f'refusing to overwrite: {destination}')
        if destination == source or source in destination.parents:
            raise ValueError('source dataset is read-only; output must be outside it')
    if output == report_dir or output in report_dir.parents or report_dir in output.parents:
        raise ValueError('output and report directories must be separate')
    annotations = source / 'annotations-snapshot.jsonl'
    frozen_path = source / 'frozen-manifest.json'
    annotations_sha = digest(annotations)
    proposal_doc = json.loads(proposals.read_text(encoding='utf-8'))
    if proposal_doc['source_annotations_sha256'] != annotations_sha:
        raise ValueError('proposal source_annotations SHA mismatch')
    disputed = {row['id'] for row in proposal_doc['proposals']}
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    if len({row['id'] for row in frozen}) != len(frozen):
        raise ValueError('duplicate frozen parent id')
    eligible = {row['id'] for row in frozen if row['split'] in ('train', 'val')}
    labels = {}
    # Inspect only the leading id field before deciding whether truth may be parsed.
    # The frozen exporter writes id first; fail closed for a different schema.
    id_pattern = re.compile(r'^\s*\{\s*"id"\s*:\s*"([0-9a-f]{64})"')
    with annotations.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            match = id_pattern.match(line)
            if not match:
                raise ValueError('annotation must have leading SHA256 id')
            ident = match[1]
            if ident not in eligible:
                continue
            # Snapshot is an append-only annotation history; latest event wins.
            labels[ident] = json.loads(line)
    labels = {ident: label for ident, label in labels.items() if label.get('status') == 'reviewed'}
    for label in labels.values():
        answer_for(label['text'], label['colors'], 'all')
        if not label['text']:
            raise ValueError('reviewed full text is empty')

    originals, protected = {}, defaultdict(list)
    for row in frozen:
        if row['split'] not in ('train', 'val', 'test'):
            raise ValueError('invalid frozen split')
        path = (source / row['image']).resolve()
        if source not in path.parents:
            raise ValueError('image path escapes source dataset')
        if digest(path) != row['id']:
            raise ValueError('original id is not file SHA256')
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'cannot decode original image: {row["id"]}')
        key = pixel_digest(image)
        originals[row['id']] = (path, image, key)
        protected[key].append(dict(id=row['id'], split=row['split']))
    # Originals cannot be moved or discarded to repair a previously leaky split.
    collisions = [group for group in protected.values() if len({r['split'] for r in group}) > 1]
    if collisions:
        raise ValueError('source original pixels already cross frozen splits; refusing augmentation')
    output.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    candidates, exclusions = [], []
    provenance = dict(source_dataset=str(source), source_annotations_sha256=annotations_sha,
                      frozen_manifest_sha256=digest(frozen_path), proposal_sha256=digest(proposals))

    def candidate(row, label, image_path, image, view, text, mode, colors):
        return dict(id=digest(image_path), parent_id=row['id'], image=image_path.relative_to(output).as_posix(),
                    split=row['split'], text=text, colors=colors, answer=text, target_color=mode,
                    requested_modes=[mode], view=view, truth_status='reviewed', included=True,
                    truth_source='derived view label from reviewed full text and per-character colors; no independent review of generated image',
                    source_annotation=label, source_record=row, provenance=provenance,
                    pixel_sha256=pixel_digest(image))

    def exclude(row, reason, **details):
        row['included'] = False
        row['exclusion_reason'] = reason
        exclusions.append(dict(parent_id=row['parent_id'], id=row['id'], image=row['image'],
                               view=row['view'], reason=reason, **details))

    for row in frozen:
        ident = row['id']
        if row['split'] not in ('train', 'val') or ident not in labels:
            continue
        label = labels[ident]
        path, image, _ = originals[ident]
        destination = output / 'images' / f'{ident}-full{path.suffix}'
        shutil.copyfile(path, destination)
        full = candidate(row, label, destination, image, 'full', label['text'], 'all', label['colors'])
        full['truth_source'] = 'reviewed original full text; original file bytes preserved'
        if row['split'] == 'val':
            # Preserve every original validation truth field, including known empty target answers.
            full.update(target_color=label['target_color'], answer=label['answer'])
            full['requested_modes'] = [requested_mode(row)]
        candidates.append(full)
        if row['split'] != 'train':
            continue
        if ident in disputed:
            exclusions.append(dict(parent_id=ident, view='mask', reason='known_disputed_color', generated=False))
            continue
        mode = requested_mode(row)
        color = 'black' if mode == 'all' else mode
        target = answer_for(label['text'], label['colors'], color)
        filtered, present = filter_color(image, color)
        mask_path = output / 'images' / f'{ident}-{color}.png'
        if not cv2.imwrite(str(mask_path), filtered):
            raise OSError(f'failed writing {mask_path}')
        masked = candidate(row, label, mask_path, filtered, color, target, color,
                           [c for c in label['colors'] if c == color])
        candidates.append(masked)
        if not target:
            exclude(masked, 'empty_target', mask_present=present)
        elif not present:
            exclude(masked, 'mask_absent')
        elif any(r['split'] != 'train' for r in protected.get(masked['pixel_sha256'], ())):
            exclude(masked, 'cross_split_pixels', protected_originals=protected[masked['pixel_sha256']])

    groups = defaultdict(list)
    for row in candidates:
        if row['split'] == 'train' and row['included']:
            groups[row['pixel_sha256']].append(row)
    for group in groups.values():
        texts = {r['text'] for r in group}
        if len(texts) > 1:
            for row in group:
                if row['view'] != 'full':
                    exclude(row, 'conflicting_train_pixels', conflicting_parent_ids=sorted({r['parent_id'] for r in group}))
        elif len(group) > 1:
            group.sort(key=lambda r: (r['view'] != 'full', r['parent_id'], r['image']))
            for row in group[1:]:
                exclude(row, 'duplicate_train_pixels', retained_image=group[0]['image'])

    # Fail if inputs changed while generating; no input is ever written.
    if digest(annotations) != annotations_sha or digest(frozen_path) != provenance['frozen_manifest_sha256']:
        raise ValueError('source changed during generation')
    included = [r for r in candidates if r['included']]
    counts = {split: sum(r['split'] == split for r in included) for split in ('train', 'val', 'test')}
    report = dict(schema='full-data-train-only-masked-v1', **provenance, thresholds=THRESHOLDS,
                  policy=dict(parent_splits='unchanged', val='original files and all original truth fields only',
                              test='original pixels for duplicate prevention only; annotations not parsed or copied',
                              training='original full text plus at most one nonempty requested-color mask; ALL uses literal black',
                              independent_mask_human_review=False, source_read_only=True,
                              original_cross_split_pixels='fail closed', files_excluded='retained'),
                  counts=counts, original_counts=dict(Counter(r['split'] for r in candidates if r['view'] == 'full')),
                  mask_counts=dict(Counter(r['view'] for r in included if r['view'] != 'full')),
                  exclusion_counts=dict(Counter(r['reason'] for r in exclusions)),
                  known_disputed_ids=sorted(disputed), candidates=candidates, exclusions=exclusions,
                  protected_original_count=len(originals), test_truth_parsed=False)
    write_json(output / 'manifest.json', included)
    for split in ('train', 'val', 'test'):
        with (output / f'{split}.txt').open('x', encoding='utf-8') as handle:
            handle.writelines(f"{r['image']}\t{r['text']}\n" for r in included if r['split'] == split)
    write_json(output / 'source-provenance.json', provenance)
    write_json(report_dir / 'derivation-report.json', report)
    write_json(report_dir / 'exclusions.json', exclusions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/real-reviewed-20261201-full-v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/real-full-masked-20261201-v1')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'reports/full-data-goal-20261201/masked-data')
    parser.add_argument('--proposals', type=Path, default=ROOT / 'reports/full-data-goal-20261201/data-audit/concrete-color-correction-proposals.json')
    args = parser.parse_args()
    report = build(args.data, args.output, args.report_dir, args.proposals)
    print(json.dumps({key: report[key] for key in ('counts', 'mask_counts', 'exclusion_counts')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
