"""Versioned SSD snapshot, verified file by file. Never removes previous snapshots."""
import argparse
import datetime
import hashlib
import json
import shutil
from pathlib import Path
from run_registry import discover_runs
from asset_registry import (discover_assets, verify_registered_assets, safe_files,
                            safe_relative_file)

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require_quiescent_runs(root):
    for run in registered_runs(root):
        invocation=run/'invocation.json'
        if not invocation.is_file():continue
        info = json.loads(invocation.read_text())
        if not info.get('config_only', False) and not (invocation.parent / 'exit-code.txt').is_file():
            raise RuntimeError('training still active; finish saving checkpoints before backup: ' + str(invocation.parent))


def registered_runs(root):
    """Validate pointer paths before the legacy run resolver follows them."""
    root = Path(root).resolve()
    for path in (root / 'runs').glob('*'):
        if path.is_symlink():
            raise ValueError('symlink run root refused: ' + str(path))
    for pointer in (root / 'reports/external-runs').glob('*.json'):
        if pointer.is_symlink():
            raise ValueError('symlink run pointer refused')
        record = json.loads(pointer.read_text())
        key = record['archive_name']
        if Path(key).name != key or key in {'.', '..'}:
            raise ValueError('unsafe external run archive name')
        if Path(record['path']).is_symlink():
            raise ValueError('symlink external run root refused')
        safe_relative_file(root, 'external-runs/' + key)
    return discover_runs(root)


def checkpoint_groups(root):
    groups = {}
    directories = registered_runs(root) + [Path(asset['resolved_path']) for asset in discover_assets(root)]
    files = {path for directory in directories for path in safe_files(directory)}
    for path in sorted(files):
        if path.suffix == '.states':
            prefix = path.with_suffix('')
            triple = [Path(str(prefix) + suffix) for suffix in ['.pdparams', '.pdopt', '.states']]
            if not all(item.is_file() and not item.is_symlink() for item in triple):
                raise ValueError('incomplete Paddle checkpoint triple: ' + str(prefix))
            groups[str(prefix)] = tuple(digest(item) for item in triple)
        elif path.suffix == '.pt':
            sidecar = Path(str(path) + '.sha256')
            if not sidecar.is_file() or sidecar.is_symlink():
                raise ValueError('PyTorch checkpoint SHA256 sidecar missing: ' + str(path))
            fields = sidecar.read_text().strip().split('  ', 1)
            actual = digest(path)
            if len(fields) != 2 or fields[1] != path.name or fields[0] != actual:
                raise ValueError('PyTorch checkpoint SHA256 checksum mismatch: ' + str(path))
            groups[str(path)] = (actual, digest(sidecar))
        elif path.name.endswith('.pt.sha256'):
            if not Path(str(path)[:-7]).is_file():
                raise ValueError('orphan checkpoint sidecar; .pt file missing: ' + str(path))
    return groups


def gather_project_files(root):
    root=Path(root).resolve()
    pairs=[(p,Path('local-finetune')/p.relative_to(root)) for p in safe_files(root)]
    for run in registered_runs(root):
        if run.is_relative_to(root):continue
        key=run.name+'-'+hashlib.sha256(str(run).encode()).hexdigest()[:10]
        pairs.extend((p,Path('local-finetune/external-runs')/key/p.relative_to(run))
                     for p in safe_files(run))
    # Parent assets first: nested registrations map into one archive tree.
    for asset in sorted(discover_assets(root), key=lambda item: len(Path(item['resolved_path']).parts)):
        directory = Path(asset['resolved_path'])
        if directory.is_relative_to(root):continue
        pairs.extend((p,Path('local-finetune/external-assets')/asset['archive_name']/p.relative_to(directory))
                     for p in safe_files(directory))
    unique, targets = {}, {}
    for source, relative in pairs:
        source = source.resolve()
        if source in unique:
            continue
        if relative in targets and targets[relative] != source:
            raise ValueError('conflicting backup destination: ' + str(relative))
        unique[source] = relative
        targets[relative] = source
    return sorted(unique.items(), key=lambda item: item[1].as_posix())


def asset_archive_locations(root, pairs):
    mapping = {source.resolve(): relative for source, relative in pairs}
    locations = {}
    for asset in discover_assets(root):
        directory = Path(asset['resolved_path'])
        bases = set()
        for item in asset['files']:
            source = safe_relative_file(directory, item['path']).resolve()
            if source not in mapping:
                raise ValueError('registered asset file omitted from archive plan: ' + str(source))
            base = mapping[source]
            for unused in Path(item['path']).parts:
                base = base.parent
            bases.add(base)
        if len(bases) != 1:
            raise ValueError('overlapping asset/run roots cannot form one portable asset tree; register disjoint leaf assets')
        base = bases.pop()
        locations[asset['archive_name']] = base.relative_to('local-finetune').as_posix()
    return locations


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--destination', type=Path, default=Path('/path/to/captcha-assets/snapshots'))
    p.add_argument('--include-originals', action='store_true')
    a = p.parse_args()
    require_quiescent_runs(ROOT)
    verify_registered_assets(ROOT)
    groups_before = checkpoint_groups(ROOT)
    if str(a.destination).startswith('/path/to/external-volume/') and not Path('/path/to/external-volume').is_mount():
        raise RuntimeError('TECLAST is not mounted; refusing to silently write to the internal disk')
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    dest = a.destination / stamp
    dest.mkdir(parents=True, exist_ok=False)
    pairs = gather_project_files(ROOT)
    asset_locations = asset_archive_locations(ROOT, pairs)
    if a.include_originals:
        for folder in ['captcha-workspace', '测试记录', '训练方案与资料', '研究与实测记录']:
            original = ROOT.parent / folder
            if not original.is_dir():original = ROOT.parent / 'originals' / folder
            pairs += [(p, Path('originals') / folder / p.relative_to(original)) for p in safe_files(original)]
    if any(dest.resolve().is_relative_to(source.parent.resolve()) for source, unused in pairs):
        raise ValueError('backup destination must not be inside a source tree')
    sizes = sum(p.stat().st_size for p, _ in pairs)
    source_versions = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p, _ in pairs}
    if shutil.disk_usage(dest).free < sizes + 5 * 1024**3:
        raise RuntimeError('insufficient destination space')
    manifest = []
    for i, (source, relative) in enumerate(pairs):
        before = digest(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        after = digest(target)
        if before != after or digest(source) != before:
            raise RuntimeError(f'changed during backup or corrupt copy: {source}')
        manifest.append(dict(path=relative.as_posix(), size=target.stat().st_size, sha256=after))
        if i % 1000 == 0:
            print(i, len(pairs), flush=True)
    require_quiescent_runs(ROOT)
    verify_registered_assets(ROOT)
    if checkpoint_groups(ROOT) != groups_before:
        raise RuntimeError('checkpoint group changed during backup; snapshot is incomplete and not certified')
    if any((p.stat().st_mtime_ns, p.stat().st_size) != version for p, version in source_versions.items()):
        raise RuntimeError('source files changed during backup; snapshot is not certified')
    if gather_project_files(ROOT) != [pair for pair in pairs if pair[1].parts[0] == 'local-finetune']:
        raise RuntimeError('source file set changed during backup; snapshot is not certified')
    index_relative = Path('local-finetune/external-assets/archive-locations.json')
    index = dest / index_relative
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(asset_locations, ensure_ascii=False, indent=2))
    manifest = [item for item in manifest if item['path'] != index_relative.as_posix()]
    manifest.append(dict(path=index_relative.as_posix(),size=index.stat().st_size,sha256=digest(index)))
    (dest / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (dest / 'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['path']}\n" for r in manifest))
    report = dict(destination=str(dest), files=len(manifest), bytes=sum(item['size'] for item in manifest), verified=True)
    (ROOT / 'reports/latest-backup.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
