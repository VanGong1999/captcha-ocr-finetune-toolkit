"""Read-only integrity audit of sources, data, all experiments and registered assets."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from backup import digest, require_quiescent_runs, checkpoint_groups, registered_runs
from asset_registry import discover_assets, verify_registered_assets, safe_files, safe_relative_file

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'red', 'blue', 'yellow', 'black'}


def verify_checksum_manifest(path):
    path = Path(path)
    count = 0
    for line in path.read_text().splitlines():
        fields = line.split('  ', 1)
        if len(fields) != 2:
            raise ValueError('malformed SHA256 manifest: ' + str(path))
        expected, name = fields
        target = safe_relative_file(path.parent, name)
        if not target.is_file() or digest(target) != expected:
            raise ValueError('SHA256 checksum mismatch: ' + str(target))
        count += 1
    return count


def verify_experiments(project):
    require_quiescent_runs(project)
    groups = checkpoint_groups(project)
    outcomes, manifests = [], 0
    for run in registered_runs(project):
        invocation = run / 'invocation.json'
        info = json.loads(invocation.read_text()) if invocation.is_file() else {}
        marker = run / 'exit-code.txt'
        exit_code = int(marker.read_text().strip()) if marker.is_file() else None
        outcomes.append(dict(path=str(run), exit_code=exit_code,
                             successful=(exit_code == 0) if exit_code is not None else None,
                             config_only=info.get('config_only', False)))
        for path in safe_files(run):
            if path.name == 'SHA256SUMS.txt':
                verify_checksum_manifest(path)
                manifests += 1
    return dict(runs=outcomes, checkpoint_groups=len(groups), archive_manifests=manifests,
                successful_experiments=sum(item['successful'] is True for item in outcomes),
                failed_experiments=sum(item['successful'] is False for item in outcomes),
                note='Artifact integrity is independent of experiment success; failed experiments are preserved.')


def verify_hf_sources(project):
    project = Path(project).resolve()
    assets = discover_assets(project)
    files_checked, reports = 0, []
    for source in sorted((project / 'reports/accuracy-goal').glob('hf-*-source.json')):
        report = json.loads(source.read_text())
        relative = source.relative_to(project).as_posix()
        matches = [asset for asset in assets if asset.get('source_report') == relative
                   or Path(asset['path']) == Path(report['local_dir'])]
        if len(matches) != 1:
            raise ValueError('HF model must have exactly one registered immutable asset: ' + str(source))
        directory = Path(matches[0]['resolved_path'])
        for name, expected in report['files'].items():
            path = safe_relative_file(directory, name)
            if not path.is_file() or digest(path) != expected:
                raise ValueError('HF source file SHA256 checksum mismatch: ' + str(path))
            files_checked += 1
        reports.append(dict(report=relative, model=str(directory), revision=report.get('revision'),
                            files=len(report['files'])))
    return dict(models=len(reports), files=files_checked, provenance=reports)


def verify_synthetic_dataset(directory):
    from PIL import Image
    directory = Path(directory)
    records = json.loads(safe_relative_file(directory, 'manifest.json').read_text())
    seen, lines, counts = {}, defaultdict(list), Counter()
    for row in records:
        split = row['split']
        if split not in {'train', 'val', 'test'}:
            raise ValueError('unknown synthetic split: ' + str(split))
        text, colors = row.get('text', ''), row.get('colors', [])
        if not text or any(value in text for value in '\t\n\r'):
            raise ValueError('invalid synthetic text')
        if len(colors) != len(text) or any(color not in COLORS for color in colors):
            raise ValueError('invalid synthetic per-character colors')
        target = row.get('target_color')
        if target not in COLORS or row.get('answer') != ''.join(c for c, color in zip(text, colors) if color == target):
            raise ValueError('invalid synthetic color answer')
        if row.get('truth_status') not in {'synthetic_known', 'synthesized'}:
            raise ValueError('synthetic truth provenance missing')
        image_path = safe_relative_file(directory, row['image'])
        with Image.open(image_path) as image:
            pixels = image.convert('RGB')
            pixel_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        if row.get('sha256') and digest(image_path) != row['sha256']:
            raise ValueError('synthetic image file SHA256 mismatch: ' + str(image_path))
        if row.get('id') and row['id'] != pixel_hash:
            raise ValueError('synthetic image pixel SHA256 mismatch: ' + str(image_path))
        if pixel_hash in seen:
            raise ValueError('synthetic duplicate pixels/split leakage: ' + str((seen[pixel_hash], split)))
        seen[pixel_hash] = split
        counts[split] += 1
        lines[split].append(row['image'] + '\t' + text)
    if not records:
        raise ValueError('empty synthetic dataset')
    for split, expected in lines.items():
        listing = safe_relative_file(directory, split + '.txt')
        if listing.read_text().splitlines() != expected:
            raise ValueError('synthetic label listing/manifest split mismatch: ' + str(listing))
    return dict(path=str(directory), samples=len(records), splits=dict(counts),
                unique_pixels=len(seen), colors_and_answers_verified=True)


def original_directory(project, folder):
    project = Path(project)
    for path in [project.parent / folder, project.parent / 'originals' / folder]:
        if path.is_dir() and not path.is_symlink():
            return path
    raise RuntimeError('required original data unavailable: ' + folder)


def verify_all(project):
    project = Path(project).resolve()
    require_quiescent_runs(project)
    reports = {'scope': 'All internal/registered external experiments plus immutable assets; integrity does not imply experiment success.'}
    assets = verify_registered_assets(project)
    reports['immutable_assets'] = [dict(kind=asset['kind'], path=asset['resolved_path'],
        manifest_sha256=asset['manifest_sha256'], files=len(asset['files'])) for asset in assets]
    reports['experiments'] = verify_experiments(project)
    reports['hf_models'] = verify_hf_sources(project)
    reports['registered_synthetic_datasets'] = [verify_synthetic_dataset(asset['resolved_path'])
                                               for asset in assets if asset['kind'] == 'synthetic']
    provenance = json.loads((project / 'reports/source-provenance.json').read_text())
    for item in provenance['files']:
        source = safe_relative_file(project / 'vendor/PaddleOCR-src', item['path'])
        blob = source.read_bytes()
        if hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() != item['sha']:
            raise ValueError('upstream source Git blob checksum mismatch: ' + item['path'])
    reports['verified_upstream_source_files'] = len(provenance['files'])
    rows = json.loads((project / 'data/real-v1/manifest.json').read_text())
    original = original_directory(project, 'captcha-workspace') / 'ticket-captcha/dataset'
    hashes = {}
    for row in rows:
        if digest(safe_relative_file(project / 'data/real-v1', row['image'])) != row['id']:
            raise ValueError('real snapshot image checksum mismatch')
        for source in row['sources']:
            if digest(safe_relative_file(original, source)) != row['id']:
                raise ValueError('original real image checksum mismatch')
        if row['id'] in hashes:
            raise ValueError('duplicate real image ID')
        hashes[row['id']] = row['split']
    historical = json.loads((original_directory(project, '测试记录') / 'manifest.json').read_text())
    reserved = [sample['sha256'] for sample in historical['samples'] if sample['sha256'] in hashes]
    if not all(hashes[value] == 'test' for value in reserved):
        raise ValueError('historical test image leaked into train/val')
    reports['real_unique_images'] = len(rows)
    reports['historical_test_images_reserved'] = len(reserved)
    reports['legacy_synthetic'] = verify_synthetic_dataset(project / 'data/synthetic-v1')
    synth = json.loads((project / 'data/synthetic-v1/manifest.json').read_text())
    texts = {split: {row['text'] for row in synth if row['split'] == split} for split in ['train', 'val']}
    if texts['train'] & texts['val']:
        raise ValueError('legacy synthetic text leakage')
    parents = {row['sha256']: row['split'] for row in synth}
    views = json.loads((project / 'data/synthetic-color-v2/manifest.json').read_text())
    by_hash = defaultdict(set)
    for row in views:
        if row['split'] != parents[row['parent_id']]:
            raise ValueError('derived view split differs from frozen parent')
        if digest(safe_relative_file(project / 'data/synthetic-color-v2', row['image'])) != row['sha256']:
            raise ValueError('derived image checksum mismatch')
        if row['included']:
            by_hash[row['sha256']].add(row['split'])
    if not all(len(splits) == 1 for splits in by_hash.values()):
        raise ValueError('included derived pixels leak across splits')
    reports['derived_views_preserved'] = len(views)
    reports['cross_split_pixel_duplicates_excluded'] = sum(not row['included'] for row in views)
    reports['verified'] = True
    return reports


if __name__ == '__main__':
    report = verify_all(ROOT)
    (ROOT / 'reports/artifact-verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
