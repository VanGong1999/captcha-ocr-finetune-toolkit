"""Create color-filtered training views without changing parent split or truth."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
from colors import filter_color, THRESHOLDS


def derive(data, output):
    data, output = Path(data), Path(output)
    if (data / 'manifest.json').is_file():
        records = json.loads((data / 'manifest.json').read_text())
        if not all(r.get('truth_status') == 'synthetic_known' for r in records):
            raise ValueError('for real data use a reviewed export, never the unlabelled snapshot')
    else:
        rows = json.loads((data / 'frozen-manifest.json').read_text())
        labels = {}
        for line in (data / 'annotations-snapshot.jsonl').read_text().splitlines():
            label = json.loads(line)
            labels[label['id']] = label
        fields = {'text', 'colors', 'status', 'target_color', 'answer', 'reviewed_at'}
        records = [{**r, **{k: v for k, v in labels[r['id']].items() if k in fields}} for r in rows
                   if labels.get(r['id'], {}).get('status') == 'reviewed']
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    lines = {s: [] for s in ['train', 'val', 'test']}
    derived, rejected, empty = [], [], []
    for row in records:
        parent = row.get('id') or row['sha256']
        image = cv2.imread(str(data / row['image']))
        if image is None:
            raise ValueError('missing parent image')
        for color in ['full', 'red', 'blue', 'yellow', 'black']:
            text = row['text'] if color == 'full' else ''.join(c for c, col in zip(row['text'], row['colors']) if col == color)
            if not text:
                empty.append(dict(parent_id=parent, color=color, status='known_empty_not_ctc_training'))
                continue
            filtered, present = (image, True) if color == 'full' else filter_color(image, color)
            if not present:
                rejected.append(dict(parent_id=parent, color=color, status='needs_review_mask_missing'))
                continue
            name = f'images/{parent}-{color}.png'
            cv2.imwrite(str(output / name), filtered)
            derived.append(dict(parent_id=parent, image=name, split=row['split'], text=text,
                                view=color, sha256=hashlib.sha256((output / name).read_bytes()).hexdigest(),
                                truth_status=row.get('truth_status', 'reviewed')))
    # Different parent images can yield identical pixels after color filtering.
    # Keep the parent split fixed and keep every file, but exclude lower-priority
    # duplicates from training/evaluation lists (test > val > train).
    priority = {'train': 0, 'val': 1, 'test': 2}
    owner = {}
    for row in derived:
        sha = row['sha256']
        if sha not in owner or priority[row['split']] > priority[owner[sha]]:
            owner[sha] = row['split']
    excluded = []
    for row in derived:
        row['included'] = row['split'] == owner[row['sha256']]
        if row['included']:
            lines[row['split']].append(f"{row['image']}\t{row['text']}\n")
        else:
            excluded.append(row['image'])
    for split in lines:
        (output / f'{split}.txt').write_text(''.join(lines[split]))
    (output / 'manifest.json').write_text(json.dumps(derived, ensure_ascii=False, indent=2))
    report = dict(parent_dataset=str(data), derived_counts={s: len(v) for s, v in lines.items()},
                  thresholds=THRESHOLDS, rejected=rejected, empty_targets=empty,
                  excluded_cross_split_pixel_duplicates=excluded)
    (output / 'derivation-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print({s: len(v) for s, v in lines.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    derive(a.data, a.output)
