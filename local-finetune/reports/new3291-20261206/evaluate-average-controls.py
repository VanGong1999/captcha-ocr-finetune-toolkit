"""Two predeclared adjacent-epoch means; TRAIN/VAL only, no TEST inference."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('canonical_checkpoint_job', HERE / 'evaluate-finished-checkpoints.py')
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    if not (HERE / 'checkpoint-canonical/selection.json').is_file():
        raise RuntimeError('finish five-checkpoint comparison first')
    output = HERE / 'average-canonical'
    output.mkdir(exist_ok=False)
    selected = json.loads((HERE / 'checkpoint-canonical/selection.json').read_text())
    results = list(selected['results'])
    awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
    try:
        with job.exclusive_diagnostics():
            for pair in ('e01-e02', 'e02-e03'):
                name = 'reviewed3291-average-' + pair + '-v1'
                source = job.SSD / 'averaging-candidates' / name
                model = job.SSD / 'models' / ('hf-' + name)
                complete = json.loads((source / 'COMPLETE.json').read_text())
                if (not complete['verified'] or complete['resume_artifact']
                        or sha(source / 'verification.json') != complete['verification_sha256']
                        or sha(source / 'weights-only.pt') != complete['weights_only_sha256']
                        or sha(model / 'model.safetensors') != complete['hf_model_safetensors_sha256']):
                    raise ValueError('average candidate certification differs: ' + pair)
                cache = job.SSD / 'eval-cache' / name
                metrics_dir = output / pair
                checkpoint = source / 'weights-only.pt'
                job.call([str(job.LOCAL / '.venv-mps-full-data/bin/python'), str(job.LOCAL / 'scripts/full_data_evaluate.py'),
                          'cache', '--model', str(model), '--checkpoint', str(checkpoint), '--data', str(job.DATA),
                          '--out', str(cache), '--vocabulary', str(job.WORKSPACE / 'captcha-workspace/ticket-captcha/assets/vocabulary.txt'),
                          '--device', 'mps', '--batch', '8', '--splits', 'train', 'val'], 'average-' + pair + '-cache')
                job.call([str(job.LOCAL / '.venv/bin/python'), str(job.LOCAL / 'scripts/full_data_evaluate.py'),
                          'decode', '--cache', str(cache), '--out', str(metrics_dir), '--method', 'greedy'], 'average-' + pair + '-decode')
                metrics = json.loads((metrics_dir / 'metrics.json').read_text())
                if metrics['test_evaluated'] or metrics['val']['n'] != 594 or metrics['train']['n'] != 3501:
                    raise ValueError('average development boundary differs')
                result = {'candidate': name, 'kind': 'equal-adjacent-checkpoint-mean', 'model': str(model),
                          'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint), 'cache': str(cache),
                          'metrics': str(metrics_dir / 'metrics.json'), 'val': metrics['val']}
                results.append(result)
                job.write(output / 'progress.json', {'test_evaluated': False, 'results': results})
                print(json.dumps({'candidate': name, 'val_business_exact': metrics['val']['business_exact'],
                                   'val_accepted_exact': metrics['val']['accepted_exact'],
                                   'val_full_exact': metrics['val']['full_exact'], 'n': 594}), flush=True)
        ranked = sorted(results, key=lambda r: (r['val']['business_exact'], r['val']['full_exact'], -r['val']['full_cer']), reverse=True)
        job.write(output / 'selection.json', {'test_evaluated': False, 'results': results,
                    'policy': 'Same frozen3501TRAIN calibration and594VAL exact business answer; retained/five epochs/two predeclared adjacent means. Tie-break full exact then full CER. No TEST tuning.',
                    'ranked': [r['candidate'] for r in ranked], 'winner': ranked[0]})
    finally:
        if awake.poll() is None:
            awake.terminate()


if __name__ == '__main__':
    main()
