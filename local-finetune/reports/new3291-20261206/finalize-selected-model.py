"""Seal the development winner, certify its standalone bundle, then test once."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]
SSD = Path('/path/to/captcha-assets/new3291-goal-20261206')
sys.path.insert(0, str(LOCAL / 'scripts'))
sys.path.insert(0, str(LOCAL / 'macos-acceleration'))
from accelerator_guard import exclusive_diagnostics
from experiment_lock import digest
from full_data_predict import characters_digest, validate_pipeline

ENV = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
ENV.pop('PYTORCH_ENABLE_MPS_FALLBACK', None)


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def call(command, stage, output):
    started = time.monotonic()
    with (output / (stage + '.log')).open('xb') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=ENV)
        save(output / (stage + '-start.json'), {'pid': child.pid, 'command': command,
                                                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
        code = child.wait()
    save(output / (stage + '-exit.json'), {'exit_code': code, 'seconds': time.monotonic() - started})
    if code:
        raise RuntimeError(stage + ' failed; stop before any later stage')


def main():
    source = HERE / 'average-canonical/selection.json'
    if not source.is_file():
        raise RuntimeError('Both predeclared average comparisons must finish before selection')
    selection = json.loads(source.read_text())
    if selection['test_evaluated']:
        raise ValueError('Selection must precede TEST evaluation')
    winner = selection['winner']
    metrics_path = Path(winner['metrics'])
    metrics = json.loads(metrics_path.read_text())
    if metrics['test_evaluated'] or metrics['train']['n'] != 3501 or metrics['val']['n'] != 594:
        raise ValueError('Unexpected development selection population')
    # All nontrivial decoder controls are predeclared and scored before this lock.
    controls = HERE / 'decoder-controls-epoch002-v1'
    for method in ('tax_greedy', 'tax_beam_length'):
        control = json.loads((controls / method / 'metrics.json').read_text())
        if control['test_evaluated'] or control['val']['business_exact'] > metrics['val']['business_exact']:
            raise ValueError('Decoder screen requires explicit selection review')
    cache_path = Path(metrics['cache']) / 'manifest.json'
    cache = json.loads(cache_path.read_text())
    if digest(cache_path) != metrics['cache_manifest_sha256']:
        raise ValueError('Selected development cache changed')
    model = Path(cache['model'])
    checkpoint = Path(cache['checkpoint'])
    pipeline = {'schema': 'full-data-pipeline-v1', 'characters_sha256': characters_digest(cache['characters']),
                 'decoder': {'method': metrics['method'], 'beam_width': metrics['beam_width'], 'top_k': metrics['top_k']},
                 'color': metrics['config']}
    if metrics['method'].startswith('tax_'):
        pipeline['decoder']['allowed_indices'] = cache['tax_allowed_indices']
    validate_pipeline(pipeline, cache['characters'])
    output = HERE / 'selected-release-v1'
    output.mkdir(exist_ok=False)
    pipeline_path = output / 'pipeline-config.json'
    save(pipeline_path, pipeline)
    bundle = SSD / 'selected/reviewed3291-canonical-best-v1'
    lock = output / 'selected-model-lock.json'
    final = output / 'final-test'
    save(output / 'selection-before-test.json', {
        'candidate': winner['candidate'], 'selection_source_sha256': digest(source),
        'selected_metrics_sha256': digest(metrics_path), 'selected_checkpoint_sha256': digest(checkpoint),
        'selected_val': metrics['val'], 'test_evaluated': False,
        'decoder_decision': 'Retain greedy: identical-vocabulary control and beam8/topk16+4/6 control gave no VAL gain; no additional search.',
        'selection_policy': selection['policy'], 'all_candidates': selection['results']})
    awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
    try:
        with exclusive_diagnostics():
            call([str(LOCAL / '.venv/bin/python'), str(LOCAL / 'scripts/full_data_final.py'), 'lock',
                  '--candidate-id', winner['candidate'], '--model', str(model), '--checkpoint', str(checkpoint),
                  '--pipeline-config', str(pipeline_path), '--validation-cache', str(cache_path),
                  '--validation-metrics', str(metrics_path), '--data', cache['source_data'],
                  '--selection-policy', str(HERE / 'final-exposure-policy.json'), '--out', str(lock)], 'seal-selection', output)
            call([str(LOCAL / '.venv-mps-full-data/bin/python'), str(LOCAL / 'scripts/full_data_export.py'),
                  '--lock', str(lock), '--out', str(bundle), '--device', 'mps',
                  '--requirements', str(LOCAL / 'reports/full-data-goal-20261201/requirements-mps-full-data-actual.txt')], 'certify-export', output)
            certification = json.loads((bundle / 'verification.json').read_text())
            if (not certification['verified'] or certification['validation_images'] != 594
                    or not certification['all_model_tensors_bitwise_equal'] or certification['test_evaluated']):
                raise ValueError('Standalone export was not fully certified')
            call([str(LOCAL / '.venv-mps-full-data/bin/python'), str(LOCAL / 'scripts/full_data_final.py'),
                  'evaluate', '--lock', str(lock), '--out', str(final), '--device', 'mps'], 'evaluate-final-test-once', output)
        result = json.loads((final / 'metrics.json').read_text())
        if result['parameters_fitted_on_test'] or result['all_test']['n'] != 655:
            raise ValueError('Unexpected final TEST evidence')
        summary = {'status': 'complete-local-model-validation', 'candidate': winner['candidate'],
                   'bundle': str(bundle), 'lock_sha256': digest(lock), 'val': metrics['val'],
                   'final_test': result, 'test_evaluations': 1,
                   'publication_complete': False, 'invoice_website_end_to_end_validated': False}
        save(output / 'local-model-result.json', summary)
        print(json.dumps({'status': summary['status'], 'candidate': winner['candidate'], 'bundle': str(bundle),
                          'val_accepted_exact': metrics['val']['accepted_exact'], 'val_n': 594,
                          'test_accepted_exact': result['all_test']['accepted_exact'], 'test_n': 655}), flush=True)
    finally:
        if awake.poll() is None:
            awake.terminate()


if __name__ == '__main__':
    main()
