"""One authorized public upload of the independently verified historical snapshot."""
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import time

os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_XET_HIGH_PERFORMANCE'] = '0'
os.environ['HF_HUB_DISABLE_XET'] = '1'
logging.disable(logging.CRITICAL)  # Backend retries may otherwise log signed URLs.
from huggingface_hub import HfApi, hf_hub_download

REPORT = Path(__file__).resolve().parent / 'remote-publication'
ROOT = Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-models-archive-v1')
REPO = 'gong0907/tax-invoice-captcha-ocr'
CACHE = Path('/path/to/captcha-assets/new3291-goal-20261206/tools/hf-remote-verification-cache')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def receipt(name, value):
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / name).write_text(json.dumps(value, indent=2) + '\n')


def main():
    started = time.monotonic()
    verification = json.loads((REPORT.parent / 'model-stage/root-byte-verification.json').read_text())
    if verification['status'] != 'verified' or sha(ROOT / 'PUBLIC_FILE_MANIFEST.json') != verification['manifest_sha256']:
        raise ValueError('verified snapshot manifest changed')
    records = json.loads((ROOT / 'PUBLIC_FILE_MANIFEST.json').read_text())['files']
    records.append({'path': 'PUBLIC_FILE_MANIFEST.json', 'sha256': sha(ROOT / 'PUBLIC_FILE_MANIFEST.json'),
                    'bytes': (ROOT / 'PUBLIC_FILE_MANIFEST.json').stat().st_size})
    api = HfApi()
    if api.whoami()['name'] != 'gong0907':
        raise ValueError('unexpected Hugging Face account')
    api.create_repo(repo_id=REPO, repo_type='model', private=False, exist_ok=True)
    info = api.repo_info(REPO, repo_type='model')
    if info.private:
        raise ValueError('destination exists as private; refusing an implicit visibility change')
    receipt('models-upload-start.json', {'repo_id': REPO, 'private': False, 'scope': 'verified historical snapshot only',
                                          'files': len(records), 'bytes': sum(x['bytes'] for x in records),
                                          'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print('Public destination confirmed; uploading exact verified file allowlist.', flush=True)
    commit = api.upload_folder(repo_id=REPO, repo_type='model', folder_path=ROOT,
                               allow_patterns=[x['path'] for x in records],
                               commit_message='Publish tensor-verified historical model archive (43 versions)',
                               commit_description='Historical snapshot only. Active new3291 training and its eventual selected release are not yet included.')
    revision = commit.oid
    receipt('models-upload-commit.json', {'repo_id': REPO, 'revision': revision, 'commit_url': commit.commit_url,
                                          'seconds': time.monotonic() - started})
    print('Upload committed; verifying remote content and anonymous visibility.', flush=True)
    info = HfApi(token=False).repo_info(REPO, repo_type='model', revision=revision, files_metadata=True)
    if info.private:
        raise ValueError('anonymous public check failed')
    siblings = {item.rfilename: item for item in info.siblings}
    verified, lfs_count, downloaded_count = [], 0, 0
    for item in records:
        remote = siblings.get(item['path'])
        if remote is None or remote.size != item['bytes']:
            raise ValueError('remote missing/size mismatch: ' + item['path'])
        if remote.lfs:
            remote_sha = remote.lfs.get('sha256') if isinstance(remote.lfs, dict) else remote.lfs.sha256
            if remote_sha != item['sha256']:
                raise ValueError('remote LFS SHA256 differs: ' + item['path'])
            method = 'remote-lfs-sha256-and-size'
            lfs_count += 1
        else:
            local = hf_hub_download(REPO, item['path'], repo_type='model', revision=revision,
                                    token=False, cache_dir=CACHE)
            if sha(local) != item['sha256']:
                raise ValueError('remote downloaded SHA256 differs: ' + item['path'])
            method = 'anonymous-download-sha256'
            downloaded_count += 1
        verified.append({'path': item['path'], 'sha256': item['sha256'], 'method': method})
    receipt('models-remote-verification.json', {'status': 'verified', 'scope': 'historical snapshot; new3291 training pending',
                                               'repo_id': REPO, 'revision': revision, 'private': False,
                                               'files': len(verified), 'lfs_sha256_files': lfs_count,
                                               'anonymous_download_sha256_files': downloaded_count,
                                               'seconds': time.monotonic() - started, 'verified': verified})
    print(json.dumps({'status': 'verified', 'repo_id': REPO, 'revision': revision, 'files': len(verified)}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        response = getattr(error, 'response', None)
        failure = {'status': 'failed', 'error_type': type(error).__name__,
                   'http_status': getattr(response, 'status_code', None),
                   'reason': str(error) if isinstance(error, ValueError) else 'See exception type and HTTP status; credentials are not logged.'}
        receipt('models-upload-failure.json', failure)
        print(json.dumps(failure), flush=True)
        raise SystemExit(1)
