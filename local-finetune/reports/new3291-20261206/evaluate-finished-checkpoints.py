"""Sequential TRAIN-calibrated VAL comparison; deliberately never opens TEST."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPORT = Path(__file__).resolve().parent
LOCAL = REPORT.parents[1]
WORKSPACE = LOCAL.parent
SSD = Path('/path/to/captcha-assets/new3291-goal-20261206')
DATA = SSD / 'data/real-reviewed3291-plus-old-full-v1'
MODEL = SSD / 'models/hf-v5-average-train-expanded-v1'
RUN = SSD / 'runs/v5-average-expanded-real-mask-lr1e5-v1'
sys.path.insert(0, str(LOCAL / 'macos-acceleration'))
from accelerator_guard import exclusive_diagnostics


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def call(command, name):
    out = REPORT / 'checkpoint-canonical'
    started = time.monotonic()
    with (out / (name + '.log')).open('xb') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=ENV)
        write(out / (name + '-start.json'), {'pid': child.pid, 'command': command,
                                             'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
        code = child.wait()
    write(out / (name + '-exit.json'), {'exit_code': code, 'seconds': time.monotonic() - started})
    if code:
        raise RuntimeError(name + ' failed; preserve outputs and inspect receipt')


ENV = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
ENV.pop('PYTORCH_ENABLE_MPS_FALLBACK', None)


def main():
    if json.loads((REPORT / 'train-exit.json').read_text())['exit_code'] != 0:
        raise RuntimeError('training did not exit successfully')
    # Run only after the acceleration worker has explicitly released its lock.
    proof = json.loads((REPORT / 'data-audit/freeze-verification.json').read_text())
    if sha(DATA / 'frozen-manifest.json') != proof['full_manifest_sha256']:
        raise ValueError('canonical dataset manifest changed')
    if sha(DATA / 'annotations-snapshot.jsonl') != proof['full_annotations_sha256']:
        raise ValueError('canonical annotation snapshot changed')
    out = REPORT / 'checkpoint-canonical'
    out.mkdir(exist_ok=False)
    checkpoints = [p for p in sorted(RUN.glob('epoch-*.pt')) if p.stem != 'epoch-000']
    if len(checkpoints) != json.loads((RUN / 'summary.json').read_text())['completed_epochs']:
        raise ValueError('completed checkpoint inventory differs')
    results = []
    baseline = json.loads((REPORT / 'baseline-canonical/metrics.json').read_text())
    results.append({'candidate': 'retained-v5-average', 'kind': 'retained-floor',
                    'metrics': str(REPORT / 'baseline-canonical/metrics.json'), 'val': baseline['val']})
    awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
    try:
        with exclusive_diagnostics():
            for checkpoint in checkpoints:
                name = checkpoint.stem
                cache = SSD / 'eval-cache' / ('reviewed3291-' + name + '-v1')
                metric_dir = out / name
                call([str(LOCAL / '.venv-mps-full-data/bin/python'), str(LOCAL / 'scripts/full_data_evaluate.py'),
                      'cache', '--model', str(MODEL), '--checkpoint', str(checkpoint), '--data', str(DATA),
                      '--out', str(cache), '--vocabulary', str(WORKSPACE / 'captcha-workspace/ticket-captcha/assets/vocabulary.txt'),
                      '--device', 'mps', '--batch', '8', '--splits', 'train', 'val'], name + '-cache')
                cache_manifest = json.loads((cache / 'manifest.json').read_text())
                if len(cache_manifest['records']) != 4095 or any(r['row']['split'] not in {'train', 'val'} for r in cache_manifest['records']):
                    raise ValueError('cache does not contain exactly development rows')
                call([str(LOCAL / '.venv/bin/python'), str(LOCAL / 'scripts/full_data_evaluate.py'),
                      'decode', '--cache', str(cache), '--out', str(metric_dir), '--method', 'greedy'], name + '-decode')
                metrics = json.loads((metric_dir / 'metrics.json').read_text())
                if metrics['test_evaluated'] or metrics['val']['n'] != 594:
                    raise ValueError('invalid canonical validation boundary')
                results.append({'candidate': name, 'kind': 'new-finetune', 'checkpoint': str(checkpoint),
                                'checkpoint_sha256': sha(checkpoint), 'metrics': str(metric_dir / 'metrics.json'),
                                'cache': str(cache), 'val': metrics['val']})
                write(out / 'progress.json', {'test_evaluated': False, 'results': results})
                print(json.dumps({'candidate': name, 'val_business_exact': metrics['val']['business_exact'],
                                   'val_full_exact': metrics['val']['full_exact'], 'samples': 594}), flush=True)
        ranked = sorted(results, key=lambda r: (r['val']['business_exact'], r['val']['full_exact'], -r['val']['full_cer']), reverse=True)
        write(out / 'selection.json', {'test_evaluated': False,
                                        'policy': 'Canonical exact business answer on594VAL; tie-break full exact then full CER; calibration only own3501TRAIN; retained model remains eligible.',
                                        'results': results, 'ranked': [r['candidate'] for r in ranked], 'winner': ranked[0]})
    finally:
        if awake.poll() is None:
            awake.terminate()


if __name__ == '__main__':
    main()
