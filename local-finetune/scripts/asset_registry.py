"""Immutable external assets, separate from mutable training runs. Standard library only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

# Rebuildable local runtimes contain interpreter symlinks; model/data files and
# the pinned requirements remain in the verified project snapshot.
EXCLUDED = {'.venv', '.venv-mps-full-data', '.git', '__pycache__'}
KINDS = {'model', 'synthetic', 'probe', 'asset'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def safe_files(directory):
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError('symlink asset/run root refused: ' + str(directory))
    if not directory.is_dir():
        raise RuntimeError('asset/run directory missing: ' + str(directory))
    for current, folders, files in os.walk(directory, followlinks=False):
        folders[:] = sorted(name for name in folders if name not in EXCLUDED)
        for name in folders + sorted(files):
            path = Path(current) / name
            if name in EXCLUDED:
                continue
            if path.is_symlink():
                raise ValueError('untrusted symlink refused: ' + str(path))
            if name in files:
                if not path.is_file():
                    raise ValueError('non-regular asset file refused: ' + str(path))
                yield path


def safe_relative_file(directory, name):
    directory = Path(directory).resolve()
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('unsafe asset-relative path: ' + str(name))
    path = directory
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError('untrusted symlink refused: ' + str(path))
    if not path.resolve().is_relative_to(directory):
        raise ValueError('asset path escapes its root')
    return path


def inventory(directory):
    directory = Path(directory)
    return [dict(path=path.relative_to(directory).as_posix(), size=path.stat().st_size, sha256=digest(path))
            for path in sorted(safe_files(directory))]


def register_asset(project, directory, kind, name=None, source_report=None):
    project, directory = Path(project).resolve(), Path(directory)
    if directory.is_symlink():
        raise ValueError('symlink asset root refused')
    directory = directory.resolve()
    if kind not in KINDS:
        raise ValueError('unknown immutable asset kind')
    label = name or directory.name
    if not label or Path(label).name != label or label in {'.', '..'}:
        raise ValueError('asset name must be one safe path component')
    key = label + '-' + hashlib.sha256(str(directory).encode()).hexdigest()[:10]
    files = inventory(directory)
    if not files:
        raise ValueError('cannot register an empty immutable asset')
    record = dict(schema=1, path=str(directory), archive_name=key, kind=kind,
                  files=files, manifest_sha256=manifest_digest(files))
    if source_report:
        report = safe_relative_file(project, source_report)
        if not report.is_file():
            raise ValueError('asset source report missing: ' + str(report))
        record['source_report'] = str(Path(source_report))
    pointers = project / 'reports/external-assets'
    pointers.mkdir(parents=True, exist_ok=True)
    pointer = pointers / (key + '.json')
    if pointer.exists():
        if json.loads(pointer.read_text()) != record:
            raise ValueError('immutable asset manifest changed; preserve the old registration and use a new version')
    else:
        with pointer.open('x') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def discover_assets(project):
    project = Path(project).resolve()
    index_path = safe_relative_file(project, 'external-assets/archive-locations.json')
    locations = json.loads(index_path.read_text()) if index_path.is_file() else {}
    assets = []
    for pointer in sorted((project / 'reports/external-assets').glob('*.json')):
        if pointer.is_symlink():
            raise ValueError('symlink asset pointer refused')
        record = json.loads(pointer.read_text())
        key = record['archive_name']
        if Path(key).name != key or key in {'.', '..'} or record.get('schema') != 1:
            raise ValueError('invalid asset registry record')
        if manifest_digest(record['files']) != record['manifest_sha256']:
            raise ValueError('registered asset manifest checksum changed')
        candidates = []
        if key in locations:
            archived = safe_relative_file(project, locations[key])
            if not archived.is_dir():
                raise RuntimeError('registered asset archive copy missing: ' + str(archived))
            candidates.append(archived)
        candidates.append(safe_relative_file(project, 'external-assets/' + key))
        original = Path(record['path'])
        if original.is_symlink():
            raise ValueError('symlink original asset root refused')
        candidates.append(original)
        available = next((path for path in candidates if path.is_dir()), None)
        if available is None:
            raise RuntimeError('registered immutable asset unavailable: ' + record['path'])
        # Validate registered relative filenames before using any archive record.
        for item in record['files']:
            safe_relative_file(available, item['path'])
        assets.append({**record, 'resolved_path': str(available.resolve())})
    return assets


def verify_registered_assets(project):
    assets = discover_assets(project)
    for asset in assets:
        if inventory(asset['resolved_path']) != asset['files']:
            raise ValueError('immutable asset files changed or checksum mismatch: ' + asset['resolved_path'])
    return assets


def seal_probe_checkpoint(directory):
    """Append a missing legacy sidecar only after matching its pre-existing report."""
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError('symlink probe root refused')
    directory = directory.resolve()
    report = json.loads(safe_relative_file(directory, 'report.json').read_text())
    declared = Path(report['checkpoint'])
    if declared.is_absolute():
        try:
            declared = declared.resolve().relative_to(directory)
        except ValueError as error:
            raise ValueError('reported probe checkpoint escapes its asset root') from error
    checkpoint = safe_relative_file(directory, declared)
    actual = digest(checkpoint)
    if actual != report['sha256']:
        raise ValueError('legacy probe SHA256 checksum does not match its pre-existing report')
    sidecar = Path(str(checkpoint) + '.sha256')
    expected = actual + '  ' + checkpoint.name + '\n'
    if sidecar.is_symlink():
        raise ValueError('symlink probe checksum refused')
    if sidecar.exists():
        if sidecar.read_text() != expected:
            raise ValueError('existing probe SHA256 checksum differs; refusing to overwrite')
    else:
        with sidecar.open('x') as stream:
            stream.write(expected)
    return dict(checkpoint=str(checkpoint), sha256=actual, sidecar=str(sidecar),
                evidence='pre-existing report.json SHA256 matched; weight bytes unchanged')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['register', 'list', 'verify', 'seal-probe'])
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--path', type=Path)
    parser.add_argument('--kind', choices=sorted(KINDS), default='asset')
    parser.add_argument('--name')
    parser.add_argument('--source-report')
    args = parser.parse_args(argv)
    if args.command == 'seal-probe':
        if not args.path:
            parser.error('seal-probe requires --path')
        print(json.dumps(seal_probe_checkpoint(args.path), ensure_ascii=False, indent=2))
        return
    if args.command == 'register':
        if not args.path:
            parser.error('register requires --path')
        assets = [register_asset(args.project, args.path, args.kind, args.name, args.source_report)]
    else:
        assets = (verify_registered_assets(args.project) if args.command == 'verify'
                  else discover_assets(args.project))
    print(json.dumps([dict(path=asset.get('resolved_path', asset['path']), kind=asset['kind'],
                           archive_name=asset['archive_name'], files=len(asset['files']),
                           bytes=sum(item['size'] for item in asset['files'])) for asset in assets],
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
