"""Evaluate frozen canonical-v2 synthetic stress TEST only after a winner lock.

No calibration or selection logic. This script is not run on the real 3000-row
set while preparing it. Dependency/model imports stay behind complete preflight.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from PIL import Image
import asset_registry
from asset_registry import safe_files, safe_relative_file
from experiment_lock import digest, load_lock
from full_data_final import validate_final_inputs, validate_selection, wilson95
from full_data_eval_core import canonical_record, score_business

REQUIRED_DATA_FILES = ('manifest.json', 'design-policy.json', 'design-policy.json.sha256',
                       'schema-correction-policy.json', 'schema-correction-policy.json.sha256',
                       'provenance.json', 'parent-provenance.json', 'README.md')
MODE_CODES = dict(all='ALL', red='R', blue='B', yellow='Y')


def data_root(data):
    raw = Path(data).absolute()
    for path in (raw, *raw.parents):
        if path.is_symlink(): raise ValueError('Symlink data path refused: ' + str(path))
    if not raw.is_dir(): raise ValueError('Synthetic data directory missing')
    return raw.resolve()


def required_synthetic_inputs(data, source_path=None):
    """Return Paths to append to winner input_files BEFORE manually sealing it.

    Includes this evaluator, its additional closure utility, and every regular
    dataset file. The winner's original full_data_final closure remains required.
    No labels are read here; this is only safe path enumeration.
    """
    data = data_root(data)
    # safe_files intentionally excludes runtime folders. Such folders have no
    # place in this immutable dataset: reject rather than silently skip bytes.
    for current, folders, files in os.walk(data, followlinks=False):
        if any(name in asset_registry.EXCLUDED for name in folders + files):
            raise ValueError('Excluded runtime entry refused in synthetic dataset')
    paths = {path.resolve() for path in safe_files(data)}
    for name in REQUIRED_DATA_FILES:
        path = data / name
        if path not in paths: raise ValueError('Missing canonical-v2 dataset file: ' + name)
    source = Path(__file__) if source_path is None else Path(source_path)
    if source.is_symlink() or not source.is_file(): raise ValueError('Evaluator source must be a regular file')
    return paths | {source.resolve(), Path(asset_registry.__file__).resolve()}


def validate_synthetic_inputs(payload, data, source_path=None):
    required = required_synthetic_inputs(data, source_path=source_path)
    listed = {}
    for item in payload['input_files']:
        path = Path(item['path']).resolve()
        if path in listed: raise ValueError('Duplicate locked input path')
        listed[path] = item['sha256']
    missing = required - set(listed)
    if missing: raise ValueError('Synthetic resources unlocked: ' + ', '.join(map(str, sorted(missing))))
    if any(digest(path) != listed[path] for path in required):
        raise ValueError('Locked synthetic input changed')
    return required


def check_sidecar(data, filename):
    expected = digest(data / filename) + '  ' + filename + '\n'
    if (data / (filename + '.sha256')).read_text() != expected:
        raise ValueError('Synthetic frozen policy checksum mismatch: ' + filename)


def verified_rgb_image(data, row):
    name = row.get('image')
    if not isinstance(name, str) or not name or '\\' in name:
        raise ValueError('Invalid synthetic image path')
    path = safe_relative_file(data, name)
    if path.suffix.lower() != '.png' or not path.is_file(): raise ValueError('Synthetic image must be a regular PNG')
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode != 'RGB' or image.size != (120, 50):
            raise ValueError('Expected RGB120x50 PNG')
        image.load()
        if hashlib.sha256(image.tobytes()).hexdigest() != row['id']:
            raise ValueError('Synthetic pixel SHA identity mismatch')
        return image.copy()


def read_synthetic_rows(data):
    data = data_root(data)
    # Enumeration also rejects unreferenced symlinks and nonregular files.
    required_synthetic_inputs(data)
    provenance = json.loads((data / 'provenance.json').read_text())
    if (provenance.get('schema') != 'supplemental-synthetic-test-canonical-v2'
            or provenance.get('data_role') != 'synthetic_stress_test'
            or provenance.get('evaluation_performed') is not False):
        raise ValueError('Only unevaluated canonical-v2 synthetic stress TEST is accepted')
    for filename in ('design-policy.json', 'schema-correction-policy.json'): check_sidecar(data, filename)
    if provenance.get('manifest_sha256') != digest(data / 'manifest.json'):
        raise ValueError('Synthetic manifest provenance checksum mismatch')
    rows = json.loads((data / 'manifest.json').read_text())
    if not isinstance(rows, list) or not rows or provenance.get('images') != len(rows):
        raise ValueError('Synthetic manifest must contain every declared test row')
    result, seen = [], set()
    for row in rows:
        if (not isinstance(row, dict) or row.get('split') != 'test'
                or row.get('status') != 'synthesized' or row.get('truth_status') != 'synthesized'
                or row.get('data_role') != 'synthetic_stress_test'):
            raise ValueError('Every row must be synthesized stress TEST only')
        identity = row.get('id')
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError('Synthetic IDs must be unique and nonempty')
        seen.add(identity)
        if not isinstance(row.get('stratum'), str) or not row['stratum']:
            raise ValueError('Synthetic stratum required')
        canonical = canonical_record(row)
        mode = canonical['target_mode']
        if (mode not in MODE_CODES or row.get('requested_modes') != [mode]
                or row.get('target_color') != mode or row.get('mode') != MODE_CODES[mode]
                or not isinstance(row.get('answer'), str) or row['answer'] != canonical['truth_answer']):
            raise ValueError('Canonical synthetic mode/answer mismatch')
        verified_rgb_image(data, row)
        result.append(canonical)
    return result


def prepare_evaluation(lock, data):
    """Run all lock/selection/data checks before importing any model loader."""
    payload = load_lock(lock)
    lock_sha = digest(lock)
    validate_final_inputs(payload)
    validate_synthetic_inputs(payload, data)
    variant = payload['variants'][0]
    validate_selection(variant, payload['data'])
    rows = read_synthetic_rows(data)
    return dict(payload=payload, rows=rows, lock_sha256=lock_sha)


def synthetic_metrics(rows, predictions):
    def summarize(selected_rows, selected_predictions):
        metric = score_business(selected_rows, selected_predictions)
        metric['accepted_accuracy'] = metric['accepted_exact'] / metric['n'] if metric['n'] else None
        metric['accepted_accuracy_wilson95'] = wilson95(metric['accepted_exact'], metric['n'])
        metric['business_accuracy'] = metric['business_exact'] / metric['n'] if metric['n'] else None
        metric['business_accuracy_wilson95'] = wilson95(metric['business_exact'], metric['n'])
        return metric
    all_metric = summarize(rows, predictions)
    result = dict(all_test=all_metric)
    for name, field in (('by_mode', 'target_mode'), ('by_stratum', 'stratum')):
        result[name] = {}
        for value in sorted({row[field] for row in rows}):
            indices = [i for i, row in enumerate(rows) if row[field] == value]
            result[name][value] = summarize([rows[i] for i in indices], [predictions[i] for i in indices])
    return result


def verify_unchanged(prepared, lock, data):
    """Revalidate all bytes/closure and the exact winner-lock identity."""
    after = load_lock(lock)
    if digest(lock) != prepared['lock_sha256'] or after != prepared['payload']:
        raise ValueError('Winner lock changed during evaluation')
    validate_final_inputs(after)
    validate_synthetic_inputs(after, data)


def load_selected_model(variant, device):
    """Match full_data_final's CPU load, PT checksum and strict vocabulary path."""
    import torch
    from mps_ocr import load_model
    from mps_resume import verified_digest
    torch.set_num_threads(2)
    model, characters = load_model(Path(variant['model']), 'cpu')
    verified_digest(Path(variant['checkpoint']))
    state = torch.load(variant['checkpoint'], map_location='cpu', weights_only=False)
    saved = state.get('contract', {}).get('characters') if state.get('schema') == 2 else state.get('characters')
    if saved != characters: raise ValueError('Final checkpoint vocabulary mismatch')
    model.load_state_dict(state['model'], strict=True)
    del state
    model.to(device)
    return model, characters, torch.__version__


def evaluate(args):
    out = Path(args.out)
    if out.exists(): raise FileExistsError('Evaluation output must be a NEW directory')
    prepared = prepare_evaluation(args.lock, args.data)
    payload, rows = prepared['payload'], prepared['rows']
    variant = payload['variants'][0]
    protected = [data_root(args.data), Path(payload['data']).resolve(), Path(variant['model']).resolve()]
    if any(out.resolve().is_relative_to(directory) for directory in protected):
        raise ValueError('Report output must be outside frozen dataset/model directories')
    # Nothing above initialized a model; all dataset files/pixels/roles are valid.
    out.mkdir(parents=True, exist_ok=False)
    model, characters, torch_version = load_selected_model(variant, args.device)
    from full_data_predict import predict_image
    import numpy as np
    pipeline = json.loads(Path(variant['pipeline_config']).read_text())
    data = data_root(args.data)
    predictions = []; started = time.perf_counter()
    for row in rows:
        try:
            # Recheck pixel identity at use; pass only image and question mode,
            # never text/colors/answer/stratum or the synthetic row to inference.
            image = np.asarray(verified_rgb_image(data, row))[:, :, ::-1].copy()
            result = predict_image(model, characters, image, row['target_mode'], pipeline, device=args.device)
            pred = dict(id=row['id'], full_text=result['full_text'], answer=result['answer'],
                        status=result['status'], full_colors=result['full_colors'], selected_view=result['selected_view'])
            if any(not isinstance(pred[key], str) for key in ('full_text', 'answer', 'status')):
                raise ValueError('Prediction strings missing')
        except Exception as exc:
            pred = dict(id=row['id'], full_text='', answer='', status='error',
                        error=type(exc).__name__ + ': ' + str(exc))
        predictions.append(dict(pred, text_truth=row['text'], answer_truth=row['truth_answer'],
                                target_mode=row['target_mode'], mode=row['mode'], stratum=row['stratum']))
    metrics = synthetic_metrics(rows, predictions)
    # Reject changed locks/resources or newly added unlocked files before output.
    verify_unchanged(prepared, args.lock, data)
    report = dict(metrics, source_kind='synthetic_stress_test', lock_sha256=prepared['lock_sha256'],
                  selected_variant=payload['selected_variant'], data=str(data), device=args.device,
                  torch=torch_version, seconds=time.perf_counter() - started, all_rows_included=True,
                  parameters_fitted_on_test=False, model_selection_performed=False,
                  policy='All rows retained; errors/empty predictions count as accepted failures; strict shared score_business.',
                  limitations='Same-font/render-engine synthetic stress test; not independent official-site testing; high scores do not imply official-site 95%.')
    (out / 'predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2))
    (out / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out / 'exit-code.txt').write_text('0\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lock', 'data', 'out'): parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    evaluate(parser.parse_args(argv))


if __name__ == '__main__': main()
