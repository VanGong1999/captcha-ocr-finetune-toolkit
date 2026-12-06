"""Audit and derive an immutable reviewed dataset; never mutate source labels or roles.

All new truth is model-assisted human reviewed. Exposed61 is TRAIN-only;
existing old split membership wins. Conflicting decoded-pixel truth fails closed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import cv2

from asset_registry import digest, register_asset
from build_full_data_masked import pixel_digest, build as build_masked
from tax_captcha import answer_for, requested_mode, parse_prompt


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def metadata(source):
    return [p for p in sorted(source.rglob('*')) if p.is_file()
            and 'images' not in p.relative_to(source).parts
            and not any(x.startswith('.') for x in p.relative_to(source).parts)]


def prepare(live, old, exposed, config, output, report_dir, seed=20261206):
    live, old, exposed, config, output, report_dir = [Path(x).resolve() for x in
        (live, old, exposed, config, output, report_dir)]
    for dest in (output, report_dir):
        if dest.exists():
            raise FileExistsError(f'refusing to overwrite immutable output: {dest}')
        if any(dest == src or src in dest.parents for src in (live, old, exposed)):
            raise ValueError('output must be outside every source dataset')
    if output == report_dir or output in report_dir.parents or report_dir in output.parents:
        raise ValueError('dataset and audit destinations must be separate')
    report_dir.mkdir(parents=True)
    sources = {'live': live, 'old': old, 'exposed61': exposed}
    hashes = {name: {p.relative_to(src).as_posix(): digest(p) for p in metadata(src)}
              for name, src in sources.items()}
    vocab = json.loads(config.read_text())['character_list']
    vocab_set = set(vocab)
    events, manifests, labels = {}, {}, {}
    for name, src in sources.items():
        manifests[name] = json.loads((src / ('frozen-manifest.json' if name == 'old' else 'manifest.json')).read_text())
        event_path = src / ('annotations-snapshot.jsonl' if name == 'old' else 'annotations.jsonl')
        events[name] = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()]
        labels[name] = {a['id']: a for a in events[name]}
    exposed_ids = {r['id'] for r in manifests['exposed61']}
    validation_errors, entries = [], []
    for name in ('old', 'live'):
        seen = set()
        src = sources[name]
        for row in manifests[name]:
            ident = row['id']
            if ident in seen:
                validation_errors.append(dict(source=name, id=ident, reason='duplicate_manifest_id'))
                continue
            seen.add(ident)
            path = (src / row['image']).resolve()
            if src not in path.parents or not path.is_file():
                validation_errors.append(dict(source=name, id=ident, reason='unsafe_or_missing_image'))
                continue
            actual = digest(path)
            if actual != ident:
                validation_errors.append(dict(source=name, id=ident, reason='original_sha256_mismatch', actual=actual))
                continue
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                validation_errors.append(dict(source=name, id=ident, reason='undecodable_original'))
                continue
            annotation = labels[name].get(ident, {})
            entry = dict(source=name, row=row, label=annotation, path=path,
                         pixel_sha256=pixel_digest(image), size=[image.shape[1], image.shape[0]])
            entries.append(entry)
            if annotation.get('status') != 'reviewed':
                continue
            try:
                mode = requested_mode(row)
                expected = answer_for(annotation['text'], annotation['colors'], mode)
                if not annotation['text']:
                    raise ValueError('empty_reviewed_text')
                if annotation['answer'] != expected:
                    raise ValueError('answer_mismatch')
                if name == 'live':
                    if annotation['target_color'] != mode:
                        raise ValueError('target_mode_mismatch')
                    if parse_prompt(row['source_prompt']) != mode:
                        raise ValueError('prompt_mode_mismatch')
                    if annotation.get('source_prompt') and parse_prompt(annotation['source_prompt']) != mode:
                        raise ValueError('annotation_prompt_mode_mismatch')
                    if annotation.get('requested_modes') and annotation['requested_modes'] != row['requested_modes']:
                        raise ValueError('annotation_requested_modes_mismatch')
            except (ValueError, KeyError, TypeError) as error:
                validation_errors.append(dict(source=name, id=ident, reason=str(error)))
    write_json(report_dir / 'original-image-index.json', [dict(source=e['source'], id=e['row']['id'],
        original_image=e['row']['image'], original_split=e['row']['split'],
        pixel_sha256=e['pixel_sha256'], size=e['size'], latest_status=e['label'].get('status', 'unlabelled')) for e in entries])
    groups = defaultdict(list)
    for entry in entries:
        groups[entry['pixel_sha256']].append(entry)
    label_conflicts, old_split_conflicts, exposed_old_holdout = [], [], []
    for key, group in groups.items():
        reviewed = [e for e in group if e['label'].get('status') == 'reviewed']
        signatures = {(e['label']['text'], tuple(e['label']['colors'])) for e in reviewed}
        if len(signatures) > 1:
            label_conflicts.append(dict(pixel_sha256=key, records=[dict(source=e['source'], id=e['row']['id'],
                text=e['label']['text'], colors=e['label']['colors']) for e in reviewed]))
        old_splits = {e['row']['split'] for e in group if e['source'] == 'old'}
        if len(old_splits) > 1:
            old_split_conflicts.append(dict(pixel_sha256=key, splits=sorted(old_splits)))
        if any(e['row']['id'] in exposed_ids for e in group) and old_splits - {'train'}:
            exposed_old_holdout.append(dict(pixel_sha256=key, old_splits=sorted(old_splits)))
    reviewed_live = [e for e in entries if e['source'] == 'live' and e['label'].get('status') == 'reviewed']
    audit = dict(schema='reviewed3291-audit-v1', source_paths={k: str(v) for k, v in sources.items()},
        source_metadata_sha256=hashes, vocabulary_config=str(config), vocabulary_config_sha256=digest(config),
        seed=seed, evaluation_label='model-assisted human reviewed',
        source_image_count={k: len(manifests[k]) for k in manifests},
        annotation_event_count={k: len(events[k]) for k in events},
        latest_status_counts={k: dict(Counter(a.get('status') for a in labels[k].values())) for k in labels},
        unreadable_count=sum(e['label'].get('status') == 'unreadable' for e in entries if e['source'] == 'live'),
        unreadable_ids=sorted(e['row']['id'] for e in entries if e['source'] == 'live' and e['label'].get('status') == 'unreadable'),
        validation_errors=validation_errors, label_conflicts=label_conflicts,
        old_cross_split_pixels=old_split_conflicts, exposed_old_holdout_conflicts=exposed_old_holdout,
        old_reviewed_counts=dict(Counter(e['row']['split'] for e in entries if e['source'] == 'old' and e['label'].get('status') == 'reviewed')),
        duplicate_pixel_groups=[dict(pixel_sha256=k, records=[dict(source=e['source'], id=e['row']['id']) for e in g])
                                for k, g in groups.items() if len(g) > 1],
        overlap_live_old_ids=sorted({e['row']['id'] for e in entries if e['source'] == 'old'} & {e['row']['id'] for e in entries if e['source'] == 'live'}),
        overlap_live_old_pixels=sorted(k for k, g in groups.items() if {e['source'] for e in g} == {'old', 'live'}),
        character_coverage=dict(distinct_live_reviewed=len(set(''.join(e['label']['text'] for e in reviewed_live))),
                                unsupported_live_reviewed=sorted(set(''.join(e['label']['text'] for e in reviewed_live)) - vocab_set)))
    if validation_errors or label_conflicts or old_split_conflicts or exposed_old_holdout:
        audit['status'] = 'blocked_conflict_or_validation_error'
        write_json(report_dir / 'audit.json', audit)
        raise ValueError('audit conflict or validation failure; no trainable dataset emitted')
    # Assign complete decoded-pixel groups, preserving every old role. Exposed61 is excluded from new holdout.
    assignments, reasons, buckets = {}, {}, defaultdict(list)
    for key, group in groups.items():
        if not any(e['label'].get('status') == 'reviewed' for e in group):
            continue
        old_splits = {e['row']['split'] for e in group if e['source'] == 'old'}
        if old_splits:
            assignments[key] = next(iter(old_splits))
            reasons[key] = 'preserved_old_pixel_group_split'
        elif any(e['row']['id'] in exposed_ids for e in group):
            assignments[key] = 'train'
            reasons[key] = 'previously_publicly_scored_exposed61_train_only'
        else:
            eligible = [e for e in group if e['label'].get('status') == 'reviewed']
            modes = '+'.join(sorted({requested_mode(e['row']) for e in eligible}))
            han = any('\u3400' <= c <= '\u9fff' for e in eligible for c in e['label']['text'])
            buckets[(modes, han)].append(key)
    strata = []
    for (mode, han), keys in sorted(buckets.items()):
        keys.sort(key=lambda key: hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest())
        n = len(keys)
        nval, ntest = int(n * .15 + .5), int(n * .15 + .5)
        ntrain = n - nval - ntest
        for i, key in enumerate(keys):
            assignments[key] = 'train' if i < ntrain else 'val' if i < ntrain + nval else 'test'
            reasons[key] = 'seeded_stratified_new_pixel_group_70_15_15'
        strata.append(dict(mode=mode, contains_han=han, group_count=n, train=ntrain, val=nval, test=ntest))
    chosen = {}
    for e in entries:  # old first; preserve its label and metadata for identical SHA overlap
        if e['label'].get('status') == 'reviewed':
            chosen.setdefault(e['row']['id'], e)
    output.mkdir(parents=True)
    (output / 'images').mkdir()
    for name, src in sources.items():
        for path in metadata(src):
            dest = output / 'source-snapshots' / name / path.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    frozen, combined_labels, manifest, provenance = [], [], [], []
    for ident, e in sorted(chosen.items()):
        row, label, key = e['row'], e['label'], e['pixel_sha256']
        image_rel = f'images/{ident}{e["path"].suffix}'
        shutil.copyfile(e['path'], output / image_rel)
        result = {**row, 'image': image_rel, 'split': assignments[key], 'pixel_sha256': key,
                  'evaluation_label': 'model-assisted human reviewed', 'source_dataset': e['source'],
                  'split_provenance': reasons[key], 'source_original_split': row['split']}
        frozen.append(result)
        combined_labels.append(label)
        manifest.append({**result, **label, 'truth_status': 'reviewed', 'included': True})
        provenance.append(dict(id=ident, pixel_sha256=key, split=assignments[key], reason=reasons[key],
            sources=[dict(dataset=x['source'], id=x['row']['id'], original_split=x['row']['split']) for x in groups[key]]))
    write_json(output / 'frozen-manifest.json', frozen)
    write_json(output / 'manifest.json', manifest)
    with (output / 'annotations-snapshot.jsonl').open('x', encoding='utf-8') as stream:
        stream.writelines(json.dumps(a, ensure_ascii=False) + '\n' for a in combined_labels)
    for split in ('train', 'val', 'test'):
        with (output / f'{split}.txt').open('x', encoding='utf-8') as stream:
            stream.writelines(f'{r["image"]}\t{r["text"]}\n' for r in manifest if r['split'] == split)
    write_json(output / 'derived-split-provenance.json', provenance)
    policy = dict(schema='reviewed3291-derived-roles-v1', training_allowed=True,
        role='user_authorized_training_with_frozen_model_assisted_reviewed_holdouts',
        authorization='2026-12-06 user explicitly requested finetuning on newly human reviewed official captcha labels',
        evaluation_label='model-assisted human reviewed', blind=False, source_roles_unchanged=True,
        split_policy='Old original/pixel groups retain original split. Exposed61 train only. Remaining new decoded-pixel groups stratified by requested mode and Han presence, seed 20261206, 70/15/15.',
        holdout_limitations='Humans saw model suggestions for all new examples. Prior publicly scored exposed61 excluded from new holdouts. Existing old holdouts retain their historical exposure.',
        mask_policy='No derived test views may enter training; masks must inherit TRAIN parent split.')
    write_json(output / 'policy.json', policy)
    counts = dict(Counter(r['split'] for r in frozen))
    new_counts = dict(Counter(assignments[e['pixel_sha256']] for e in reviewed_live))
    split_chars = {s: set(''.join(r['text'] for r in manifest if r['split'] == s)) for s in ('train', 'val', 'test')}
    audit.update(status='frozen', output=str(output), counts=counts, new_reviewed_counts=new_counts,
        unique_original_count=len(frozen), strata=strata,
        exposed61_reviewed_count=sum(e['row']['id'] in exposed_ids for e in reviewed_live),
        exposed61_reviewed_splits=dict(Counter(assignments[e['pixel_sha256']] for e in reviewed_live if e['row']['id'] in exposed_ids)),
        cross_split_pixel_groups=[dict(pixel_sha256=k) for k, g in groups.items() if len({assignments[k] for e in g if e['label'].get('status') == 'reviewed'}) > 1],
        characters_by_split={k: len(v) for k, v in split_chars.items()},
        unsupported_characters_by_split={k: sorted(v - vocab_set) for k, v in split_chars.items()},
        holdout_characters_not_in_train={s: sorted(split_chars[s] - split_chars['train']) for s in ('val', 'test')},
        output_sha256={p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()})
    # Revalidate byte snapshots and live source stability after the export.
    for name, src in sources.items():
        for relative, sha in hashes[name].items():
            if digest(src / relative) != sha or digest(output / 'source-snapshots' / name / relative) != sha:
                raise ValueError('source metadata changed during freeze')
    for e in entries:
        if digest(e['path']) != e['row']['id']:
            raise ValueError('source original changed during freeze')
    write_json(output / 'export-report.json', {k: audit[k] for k in ('counts', 'new_reviewed_counts', 'evaluation_label', 'source_metadata_sha256')})
    write_json(report_dir / 'audit.json', audit)
    return audit


def main():
    root = Path(__file__).resolve().parents[1]
    base = Path('/path/to/captcha-assets')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', type=Path, default=base / 'full-data-goal-20261201/data/real-assisted-test500-live-20261201-v1')
    parser.add_argument('--old', type=Path, default=root / 'data/real-reviewed-20261201-full-colorfix-v2')
    parser.add_argument('--exposed', type=Path, default=base / 'full-data-goal-20261201/data/real-assisted-reviewed61-20261202-v1')
    parser.add_argument('--config', type=Path, default=base / 'full-data-goal-20261201/models/hf-domain-balanced-e03-e04-average-v1/preprocessor_config.json')
    parser.add_argument('--output', type=Path, default=base / 'new3291-goal-20261206/data/real-reviewed3291-plus-old-full-v1')
    parser.add_argument('--report-dir', type=Path, default=root / 'reports/new3291-20261206/data-audit')
    parser.add_argument('--masked-output', type=Path)
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args()
    report = prepare(args.live, args.old, args.exposed, args.config, args.output, args.report_dir)
    if args.register:
        register_asset(root, args.output, 'asset', source_report=str((args.report_dir / 'audit.json').relative_to(root)))
    if args.masked_output:
        proposals = args.report_dir / 'mask-disputed-proposals.json'
        write_json(proposals, dict(source_annotations_sha256=digest(args.output / 'annotations-snapshot.jsonl'), proposals=[]))
        masked = build_masked(args.output, args.masked_output, args.report_dir / 'masked', proposals)
        report['masked_counts'] = masked['counts']
        if args.register:
            register_asset(root, args.masked_output, 'asset', source_report=str((args.report_dir / 'masked/derivation-report.json').relative_to(root)))
    print(json.dumps({k: report[k] for k in ('counts', 'new_reviewed_counts', 'exposed61_reviewed_splits')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
