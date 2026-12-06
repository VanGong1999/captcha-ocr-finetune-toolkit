"""Download the training subset at a fixed upstream commit and verify git blob IDs."""
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '95dc316a8490a350c1d1fcf3bc80bf83d4e52450'


def fetch(item):
    path = item['path']
    dest = ROOT / 'vendor/PaddleOCR-src' / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        if dest.exists():
            blob = dest.read_bytes()
            if hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() == item['sha']:
                return path
        result = subprocess.run(['curl', '-4', '--compressed', '--fail', '--silent', '--show-error',
                                 '--connect-timeout', '10', '--max-time', '60',
                                 f'https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/{COMMIT}/{path}',
                                 '-o', str(dest)], capture_output=True)
        if result.returncode:
            continue
    blob = dest.read_bytes() if dest.exists() else b''
    if hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() != item['sha']:
        raise RuntimeError('source verification failed: ' + path)
    return path


if __name__ == '__main__':
    tree = json.loads((ROOT / 'reports/source-tree-complete.json').read_text())['tree']
    files = [x for x in tree if x['type'] == 'blob' and (
        (x['path'].startswith(('ppocr/', 'tools/', 'deploy/slim/')) and x['path'].endswith(('.py', '.txt'))) or
        x['path'] in ['configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml', 'LICENSE', 'requirements.txt'])]
    print(f'downloading {len(files)} files from {COMMIT}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for i, path in enumerate(pool.map(fetch, files)):
            if i % 25 == 0:
                print(i + 1, path, flush=True)
    (ROOT / 'reports/source-provenance.json').write_text(json.dumps(dict(
        repository='https://github.com/PaddlePaddle/PaddleOCR', tag='v3.3.2', commit=COMMIT,
        method='training subset downloaded from upstream raw, each file verified against git tree blob SHA1',
        files=files), indent=2))
    print('ALL SOURCE FILES VERIFIED', flush=True)
