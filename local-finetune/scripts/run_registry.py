"""Immutable pointers ensure external runs participate in backup and verification."""
import hashlib
import json
from pathlib import Path


def register_external_run(project,run):
    project,run=Path(project).resolve(),Path(run).resolve()
    if run.is_relative_to(project):return
    directory=project/'reports/external-runs';directory.mkdir(parents=True,exist_ok=True)
    key=run.name+'-'+hashlib.sha256(str(run).encode()).hexdigest()[:10]
    pointer=directory/(key+'.json')
    record=dict(path=str(run),archive_name=key)
    if pointer.exists():
        if json.loads(pointer.read_text())!=record:raise ValueError('external run pointer changed')
    else:pointer.write_text(json.dumps(record,indent=2))


def discover_runs(project):
    project=Path(project).resolve()
    runs={p.resolve() for p in (project/'runs').glob('*') if p.is_dir()}
    for pointer in (project/'reports/external-runs').glob('*.json'):
        record=json.loads(pointer.read_text())
        path=Path(record['path'])
        if not path.is_dir():
            archived=project/'external-runs'/record['archive_name']
            if archived.is_dir():path=archived
        if not path.is_dir():raise RuntimeError('registered external run unavailable: '+str(path))
        runs.add(path.resolve())
    return sorted(runs)
