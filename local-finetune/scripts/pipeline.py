"""Immutable image inventory, reviewed-label validation and PaddleOCR exports."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tax_captcha import MODES, answer_for, parse_prompt

COLORS = {'red', 'blue', 'yellow', 'black'}


def inspect_images(root, evaluation_hashes):
    from PIL import Image
    groups = {}
    for path in sorted(Path(root).rglob('*.png')):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as im:
            im.load()
            size = list(im.size)
        if digest not in groups:
            bucket = int(hashlib.sha256(('captcha-v1:' + digest).encode()).hexdigest()[:8], 16) % 100
            split = 'test' if digest in evaluation_hashes or bucket >= 90 else ('val' if bucket >= 80 else 'train')
            groups[digest] = {'id': digest, 'image': f'images/{digest}.png', 'split': split,
                              'size': size, 'sources': [], 'requested_colors': [], 'status': 'unlabelled'}
        groups[digest]['sources'].append(str(path.relative_to(root)))
        color = path.name.split('-')[0]
        if color in MODES and color not in groups[digest]['requested_colors']:
            groups[digest]['requested_colors'].append(color)
        sidecar = path.with_suffix('.json')
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text())
            mode = parse_prompt(meta['source_prompt'])
            if meta['image_sha256'] != digest or meta['target_mode'] != mode or color != mode:
                raise ValueError('Source prompt/image identity mismatch: ' + str(path))
            groups[digest].setdefault('requested_modes', [])
            groups[digest].setdefault('source_prompts', [])
            if mode not in groups[digest]['requested_modes']:
                groups[digest]['requested_modes'].append(mode)
            if meta['source_prompt'] not in groups[digest]['source_prompts']:
                groups[digest]['source_prompts'].append(meta['source_prompt'])
        elif color in MODES:
            mode = 'all' if color == 'black' else color
            if mode not in groups[digest].setdefault('requested_modes', []):
                groups[digest]['requested_modes'].append(mode)
    return [groups[k] for k in sorted(groups)]


def validate_label(row, label, vocabulary):
    if label.get('id') != row['id'] or label.get('status') != 'reviewed':
        raise ValueError('only reviewed labels matching the image ID may be exported')
    text, colors = label.get('text', ''), label.get('colors', [])
    if not text or len(text) > 25 or any(c in text for c in '\t\n\r'):
        raise ValueError('text must contain 1–25 characters without tabs/newlines')
    if len(colors) != len(text) or any(c not in COLORS for c in colors):
        raise ValueError('one valid color required per character')
    if set(text) - vocabulary:
        raise ValueError('out of vocabulary: ' + repr(set(text) - vocabulary))
    target = label.get('target_color')
    if target not in MODES or label.get('answer') != answer_for(text, colors, target):
        raise ValueError('target answer must match the text and character colors')
    return label


def export_records(rows, labels, vocabulary, output):
    output = Path(output)
    result = dict(train=0, val=0, test=0, empty_targets=0, unlabelled=0, unreadable=0)
    lines = {s: [] for s in ['train', 'val', 'test']}
    # Validate everything before creating files: no partial successful export.
    for row in rows:
        path = Path(row['image'])
        if path.is_absolute() or '..' in path.parts or '\t' in str(path) or '\n' in str(path):
            raise ValueError('unsafe image path')
        if row['id'] not in labels:
            result['unlabelled'] += 1
            continue
        if labels[row['id']].get('status') == 'unreadable':
            result['unreadable'] += 1
            continue
        label = validate_label(row, labels[row['id']], vocabulary)
        split = row['split']
        if split not in lines:
            raise ValueError('unknown split')
        lines[split].append(f"{path.as_posix()}\t{label['text']}\n")
        result[split] += 1
        result['empty_targets'] += not bool(label['answer'])
    output.mkdir(parents=True, exist_ok=True)
    for split, contents in lines.items():
        (output / f'{split}.txt').write_text(''.join(contents), encoding='utf-8')
    (output / 'export-report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def prepare(source, manifest, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    historical = json.loads(Path(manifest).read_text())
    evaluation_hashes = {s['sha256'] for s in historical['samples']}
    rows = inspect_images(source, evaluation_hashes)
    (destination / 'images').mkdir()
    for row in rows:
        shutil.copy2(Path(source) / row['sources'][0], destination / row['image'])
    (destination / 'manifest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    (destination / 'annotations.jsonl').touch()
    report = {'original_files': sum(len(r['sources']) for r in rows), 'unique_images': len(rows),
              'split_counts': dict(Counter(r['split'] for r in rows)),
              'requested_colors': dict(Counter(c for r in rows for c in r['requested_colors'])),
              'reserved_previous_evaluation_images': sum(r['id'] in evaluation_hashes for r in rows),
              'reviewed_labels': 0, 'training_ready': False}
    (destination / 'inventory.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'export'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--historical', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--dict', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.source, args.historical, args.data)
    else:
        rows = json.loads((args.data / 'manifest.json').read_text())
        labels = {}
        for line in (args.data / 'annotations.jsonl').read_text().splitlines():
            record = json.loads(line)
            labels[record['id']] = record
        vocabulary = set(args.dict.read_text().splitlines()) | {' '}
        args.output.mkdir(parents=True, exist_ok=False)
        result = export_records(rows, labels, vocabulary, args.output)
        shutil.copytree(args.data / 'images', args.output / 'images')
        shutil.copy2(args.data / 'manifest.json', args.output / 'frozen-manifest.json')
        shutil.copy2(args.data / 'annotations.jsonl', args.output / 'annotations-snapshot.jsonl')
        print(result)
