"""Publish only the verified15-file dataset transport; never read invoice fixtures."""
import hashlib
import json
import logging
import os
from pathlib import Path
import time
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
logging.disable(logging.CRITICAL)  # Report exception types/statuses without signed URLs.
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd

ROOT = Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-transport-v2')
REPORT = Path(__file__).resolve().parent / 'remote-publication'
CACHE = ROOT.parents[1] / 'tools/hf-remote-verification-cache'
REPO = 'gong0907/tax-invoice-captcha-datasets'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def record(name, data):
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / name).write_text(json.dumps(data, indent=2) + '\n')


def main():
    started = time.monotonic()
    manifest = ROOT / 'TRANSPORT_MANIFEST.json'
    expected = '8773212eb9c1e5a38b066174d3377d94966733bf9a06acacea929d39eb17e17b'
    if digest(manifest) != expected:
        raise ValueError('transport manifest changed')
    records = json.loads(manifest.read_text())['files']
    records = [{**r, 'path': r['file']} for r in records]
    records.append({'path': manifest.name, 'bytes': manifest.stat().st_size, 'sha256': expected})
    if len(records) != 15:
        raise ValueError('unexpected transport file count')
    for item in records:
        path = ROOT / item['path']
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('unsafe transport path')
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('transport bytes changed: ' + item['path'])
    record('datasets-local-byte-verification.json', {'status': 'verified', 'files': 15,
                                                    'bytes': sum(r['bytes'] for r in records),
                                                    'manifest_sha256': expected})
    api = HfApi()
    if api.whoami()['name'] != 'gong0907':
        raise ValueError('unexpected HF account')
    api.create_repo(repo_id=REPO, repo_type='dataset', private=False, exist_ok=True)
    if api.repo_info(REPO, repo_type='dataset').private:
        raise ValueError('destination unexpectedly private')
    record('datasets-v2-upload-start.json', {'repo_id': REPO, 'private': False, 'files': 15,
                                         'bytes': sum(r['bytes'] for r in records), 'transport': 'official HTTP/LFS'})
    print('Verified15-file public dataset transport upload starting.', flush=True)
    parent = 'bb51c6e220f94debd073e00391ef1bc36b4fff8f'
    if api.repo_info(REPO, repo_type='dataset').sha != parent:
        raise ValueError('dataset head changed; inspect before corrective commit')
    changed = ['README.md', 'README.zh-CN.md', 'README.en.md', 'TRANSPORT_MANIFEST.json']
    commit = api.create_commit(repo_id=REPO, repo_type='dataset',
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=ROOT/name) for name in changed],
        commit_message='Reconcile server LFS attributes and current source links',
        parent_commit=parent, num_threads=1)
    revision = commit.oid
    record('datasets-v2-upload-commit.json', {'repo_id': REPO, 'revision': revision,
                                          'commit_url': commit.commit_url, 'seconds': time.monotonic() - started})
    print('Dataset committed; verifying anonymous remote hashes.', flush=True)
    info = HfApi(token=False).repo_info(REPO, repo_type='dataset', revision=revision, files_metadata=True)
    if info.private:
        raise ValueError('anonymous visibility check failed')
    siblings = {r.rfilename: r for r in info.siblings}
    checked = []
    for item in records:
        remote = siblings.get(item['path'])
        if remote is None or remote.size != item['bytes']:
            raise ValueError('remote missing/size mismatch: ' + item['path'])
        if remote.lfs:
            sha = remote.lfs.get('sha256') if isinstance(remote.lfs, dict) else remote.lfs.sha256
            method = 'remote-lfs-sha256-and-size'
        else:
            path = hf_hub_download(REPO, item['path'], repo_type='dataset', revision=revision,
                                   token=False, cache_dir=CACHE)
            sha = digest(path)
            method = 'anonymous-download-sha256'
        if sha != item['sha256']:
            raise ValueError('remote SHA256 differs: ' + item['path'])
        checked.append({'path': item['path'], 'sha256': sha, 'verification': method})
    record('datasets-remote-verification.json', {'status': 'verified', 'repo_id': REPO,
                                                'revision': revision, 'private': False, 'files': 15,
                                                'seconds': time.monotonic() - started, 'verified': checked})
    print(json.dumps({'status': 'verified', 'repo_id': REPO, 'revision': revision, 'files': 15}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        response = getattr(error, 'response', None)
        result = {'status': 'failed', 'error_type': type(error).__name__,
                  'http_status': getattr(response, 'status_code', None),
                  'reason': str(error) if isinstance(error, ValueError) else 'No credentials logged; inspect HTTP status and exception type.'}
        record('datasets-v2-upload-failure.json', result)
        print(json.dumps(result), flush=True)
        raise SystemExit(1)
