"""Copy a mixed-origin TRAIN replay dataset; preserve real original VAL truth.

Use mps_train --data-kind synthetic as the loader mode. This does not change
real/synthetic truth provenance. TEST annotations are never opened.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import cv2
from build_full_data_masked import digest, pixel_digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def image_path(source, relative):
    path = (source / relative).resolve()
    if source not in path.parents:
        raise ValueError('source image escapes dataset directory')
    return path


def build(real, synthetic, frozen, output, report_dir):
    real, synthetic, frozen, output, report_dir = [Path(p).resolve() for p in (real, synthetic, frozen, output, report_dir)]
    for dest in (output, report_dir):
        if dest.exists():
            raise FileExistsError(f'refusing to overwrite {dest}')
        if any(dest == src or src in dest.parents for src in (real, synthetic, frozen)):
            raise ValueError('source datasets are read-only')
    if output == report_dir or output in report_dir.parents or report_dir in output.parents:
        raise ValueError('output and report directories must be separate')
    source_files = [real/'manifest.json', synthetic/'manifest.json', frozen/'frozen-manifest.json']
    for source in (real, synthetic):
        source_files += [source/name for name in ('provenance.json', 'source-provenance.json') if (source/name).is_file()]
    sources_sha = {str(p): digest(p) for p in source_files}
    real_rows = json.loads((real/'manifest.json').read_text(encoding='utf-8'))
    synthetic_rows = json.loads((synthetic/'manifest.json').read_text(encoding='utf-8'))
    # Only image/split metadata is used. Never open annotations-snapshot.jsonl.
    protected = defaultdict(list)
    frozen_rows = json.loads((frozen/'frozen-manifest.json').read_text(encoding='utf-8'))
    for row in frozen_rows:
        if row['split'] not in ('val', 'test'):
            continue
        path = image_path(frozen, row['image'])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('protected frozen original failed to decode')
        protected[pixel_digest(image)].append(dict(image=row['image'], split=row['split'], file_sha256=digest(path)))
    selected, skipped = [], []
    for kind, source, rows in (('real', real, real_rows), ('synthetic', synthetic, synthetic_rows)):
        for index, row in enumerate(rows):
            if row['split'] not in (('train', 'val') if kind == 'real' else ('train',)) or not row.get('included', True):
                # No image or truth fields of skipped synthetic VAL are inspected.
                skipped.append(dict(kind=kind, index=index, split=row['split'], reason='source_split_or_excluded'))
                continue
            if kind == 'real' and row.get('truth_status', row.get('status')) != 'reviewed':
                raise ValueError('real source must contain reviewed-origin records')
            if kind == 'synthetic' and (row.get('truth_status') != 'synthesized' or row.get('status') != 'synthesized'):
                raise ValueError('synthetic source must retain synthesized truth provenance')
            if not isinstance(row.get('text'), str) or not row['text']:
                raise ValueError('eligible source full text is empty')
            path = image_path(source, row['image'])
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('eligible source image failed to decode')
            file_sha = digest(path)
            if kind == 'real' and row['id'] != file_sha:
                raise ValueError('real source id must already be encoded file SHA256')
            item = dict(row)
            relative = f'images/{kind}/{index:06d}-{file_sha}{path.suffix}'
            item.update(id=file_sha, image=relative, included=True,
                        source_origin=dict(kind=kind, dataset=str(source), source_id=row.get('id'),
                                           source_image=row['image'], source_file_sha256=file_sha,
                                           source_manifest_sha256=sources_sha[str(source/'manifest.json')],
                                           source_record=row),
                        replay_pixel_sha256=pixel_digest(image))
            selected.append((item, path))
            if kind == 'real' and row['split'] == 'val':
                protected[item['replay_pixel_sha256']].append(dict(image=row['image'], split='val', source='real'))

    output.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    (output/'images/real').mkdir(parents=True)
    (output/'images/synthetic').mkdir(parents=True)
    candidates, exclusions = [], []
    for row, src in selected:
        target = output / row['image']
        with src.open('rb') as reader, target.open('xb') as writer:
            shutil.copyfileobj(reader, writer)
        if digest(target) != row['id']:
            raise ValueError('source image changed during copy')
        candidates.append(row)

    def full_original(row):
        return row['source_origin']['kind'] == 'real' and row.get('view', 'full') == 'full'

    def exclude(row, reason, **details):
        row['included'] = False
        exclusions.append(dict(id=row['id'], image=row['image'], source_origin=row['source_origin'],
                               reason=reason, **details))

    for row in candidates:
        if row['split'] == 'train' and row['replay_pixel_sha256'] in protected:
            if full_original(row):
                raise ValueError('reviewed full TRAIN original collides with protected VAL/TEST pixels')
            exclude(row, 'cross_split_pixels', protected=protected[row['replay_pixel_sha256']])
    groups = defaultdict(list)
    for row in candidates:
        if row['split'] == 'train' and row['included']:
            groups[row['replay_pixel_sha256']].append(row)
    conflicts = []
    for group in groups.values():
        if len({r['text'] for r in group}) > 1:
            conflicts.append(dict(pixel_sha256=group[0]['replay_pixel_sha256'], images=[r['image'] for r in group]))
            for row in group:
                if not full_original(row):
                    exclude(row, 'conflicting_train_pixels')
        elif len(group) > 1:
            group.sort(key=lambda r: (not full_original(r), r['source_origin']['kind'] != 'real', r['image']))
            for row in group[1:]:
                exclude(row, 'duplicate_train_pixels', retained_image=group[0]['image'])
    for path, sha in sources_sha.items():
        if digest(Path(path)) != sha:
            raise ValueError('source metadata changed during generation')
    included = [r for r in candidates if r['included']]
    # The synthetic loader does NOT filter included:false. Manifest is eligible-only.
    write_json(output/'manifest.json', included)
    for split in ('train', 'val', 'test'):
        with (output/f'{split}.txt').open('x', encoding='utf-8') as handle:
            handle.writelines(f"{r['image']}\t{r['text']}\n" for r in included if r['split'] == split)
    provenance = dict(schema='mixed-real-mask-synthetic-replay-v1', sources_sha256=sources_sha,
                      builder_sha256=digest(Path(__file__)), mixed_origin=True,
                      loader_kind='synthetic', loader_kind_meaning='permits non-human samples; per-record truth source remains unchanged',
                      source_datasets=dict(real=str(real), synthetic=str(synthetic), frozen_images=str(frozen)),
                      test_annotations_opened=False, synthetic_val_images_opened=False,
                      independent_new_human_labels=False,
                      policy='real TRAIN plus synthetic TRAIN; original real VAL only; eligible-only manifest; excluded files retained')
    write_json(output/'provenance.json', provenance)
    report = dict(**provenance, counts=dict(Counter(r['split'] for r in included)),
                  train_origin_counts=dict(Counter(r['source_origin']['kind'] for r in included if r['split']=='train')),
                  original_candidate_count=len(candidates), included_count=len(included),
                  protected_frozen_counts=dict(Counter(r['split'] for r in frozen_rows if r['split'] in ('val','test'))),
                  protected_frozen_images=[r for group in protected.values() for r in group if 'file_sha256' in r],
                  exclusion_counts=dict(Counter(r['reason'] for r in exclusions)), exclusions=exclusions,
                  skipped_source_records=skipped, conflicts=conflicts,
                  retained_reviewed_full_conflict_groups=sum(sum(full_original(r) for r in group)>1 and len({r['text'] for r in group})>1 for group in groups.values()),
                  copied_files=[dict(image=r['image'], file_sha256=r['id'], source_image=r['source_origin']['source_image'],
                                     source_dataset=r['source_origin']['dataset']) for r in candidates])
    write_json(report_dir/'replay-report.json', report)
    write_json(report_dir/'exclusions.json', exclusions)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real',type=Path,default=ROOT/'data/real-full-masked-20261201-v1')
    parser.add_argument('--synthetic',type=Path,default=ROOT/'data/synthetic-original-full-20261201-v1')
    parser.add_argument('--frozen',type=Path,default=ROOT/'data/real-reviewed-20261201-full-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'data/real-mask-synthetic6000-replay-20261201-v1')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'reports/full-data-goal-20261201/replay-data')
    args=parser.parse_args()
    report=build(args.real,args.synthetic,args.frozen,args.output,args.report_dir)
    print(json.dumps({k:report[k] for k in ('counts','train_origin_counts','exclusion_counts')}))


if __name__=='__main__':main()
