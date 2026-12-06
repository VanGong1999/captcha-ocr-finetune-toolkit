"""Export exactly one locked full-data pipeline; certify only after VAL parity.

No test predictions or test metrics are produced. Existing final-lock validation
hashes its locked resources; development cache rows must match the frozen VAL IDs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from experiment_lock import digest, load_lock
from full_data_final import (RUNTIME_SOURCES, validate_final_inputs, validate_selection,
                             predictions_path)

FIELDS = ('full_text', 'full_colors', 'answer', 'status', 'selected_view')
ROOT = Path(__file__).resolve().parents[1]


def reserve_output(output):
    Path(output).mkdir(parents=True, exist_ok=False)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def copy_resource(source, destination):
    source, destination = Path(source), Path(destination)
    expected = digest(source)
    with source.open('rb') as reader, destination.open('xb') as writer:
        shutil.copyfileobj(reader, writer)
    if digest(source) != expected or digest(destination) != expected:
        raise ValueError('Resource changed during copy: '+str(source))
    return expected


def certify_bundle(output, verification):
    output = Path(output)
    for name in ('manifest.json', 'SHA256SUMS.txt', 'verification.json'):
        if (output/name).exists():
            raise FileExistsError(output/name)
    encoded = (json.dumps(verification, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
    files = [p for p in output.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    manifest = [dict(path=p.relative_to(output).as_posix(), bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(files)]
    manifest.append(dict(path='verification.json', bytes=len(encoded), sha256=hashlib.sha256(encoded).hexdigest()))
    manifest.sort(key=lambda row: row['path'])
    write_json(output/'manifest.json', manifest)
    with (output/'SHA256SUMS.txt').open('x') as stream:
        stream.writelines(f"{r['sha256']}  {r['path']}\n" for r in manifest)
    # Certification is written LAST, after every manifest/checksum operation succeeds.
    with (output/'verification.json').open('xb') as stream:
        stream.write(encoded)


def copy_runtime(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    for name in RUNTIME_SOURCES:
        if not (source/name).is_file():
            raise ValueError('Missing runtime source: '+name)
    reserve_output(destination)
    hashes = {}
    for name in RUNTIME_SOURCES:
        hashes[name] = digest(source/name)
        copy_resource(source/name, destination/name)
        if digest(destination/name) != hashes[name]:
            raise ValueError('Runtime changed during copy: '+name)
    return hashes


def load_selected_lock(path):
    payload = load_lock(path)
    validate_final_inputs(payload)
    variant = payload['variants'][0]
    validate_selection(variant, payload['data'])
    return payload, variant


def validation_predictions(predictions, ids):
    selected = [r for r in predictions if r.get('split') == 'val']
    if (len(ids) != len(set(ids)) or len(selected) != len(ids)
            or len({r.get('id') for r in selected}) != len(selected)
            or {r.get('id') for r in selected} != set(ids)):
        raise ValueError('Selected prediction VAL IDs differ')
    if any(any(field not in r for field in FIELDS) for r in selected):
        raise ValueError('Selected predictions require all five output fields')
    return {r['id']: {field: r[field] for field in FIELDS} for r in selected}


def validation_cache_rows(cache, frozen_val_ids):
    """Certify the complete frozen split, including expanded datasets."""
    from full_data_eval_core import canonical_record
    ids = list(frozen_val_ids)
    rows = [canonical_record(entry['row']) for entry in cache['records']
            if entry['row']['split'] == 'val']
    actual = [row['id'] for row in rows]
    if (not ids or len(ids) != len(set(ids)) or len(actual) != len(ids)
            or len(actual) != len(set(actual)) or set(actual) != set(ids)):
        raise ValueError('Export cache must match every frozen VAL ID exactly once')
    return rows


def export_bundle(lock_path, output, *, device='cpu', requirements=None):
    lock_path, output = Path(lock_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    payload, variant = load_selected_lock(lock_path)
    source_root = Path(__file__).resolve().parent
    # Preflight runtime closure before creating any partially built bundle.
    for name in RUNTIME_SOURCES:
        if not (source_root/name).is_file():
            raise ValueError('Missing runtime source: '+name)
    cache = json.loads(Path(variant['validation_cache']).read_text())
    metrics = json.loads(Path(variant['validation_metrics']).read_text())
    from evaluation_data import read_records
    frozen_val_ids = [row['id'] for row in read_records(payload['data'], 'reviewed', 'val')]
    rows = validation_cache_rows(cache, frozen_val_ids)
    expected = validation_predictions(json.loads(predictions_path(variant).read_text()), [r['id'] for r in rows])
    reserve_output(output)
    import cv2
    import torch
    from mps_ocr import load_model
    from mps_resume import verified_digest
    from full_data_predict import predict_image, validate_pipeline
    torch.set_num_threads(2)
    original, characters = load_model(Path(variant['model']), 'cpu')
    checkpoint_sha = verified_digest(Path(variant['checkpoint']))
    state = torch.load(variant['checkpoint'], map_location='cpu', weights_only=False)
    saved_characters = state.get('contract', {}).get('characters') if state.get('schema') == 2 else state.get('characters')
    if saved_characters != characters:
        raise ValueError('Checkpoint/model character vocabulary mismatch')
    original.load_state_dict(state['model'], strict=True)
    del state
    pipeline = validate_pipeline(json.loads(Path(variant['pipeline_config']).read_text()), characters)
    original.eval()
    model_dir = output/'model'
    original.save_pretrained(model_dir, safe_serialization=True)
    copy_resource(Path(variant['model'])/'preprocessor_config.json', model_dir/'preprocessor_config.json')
    copy_resource(variant['pipeline_config'], output/'pipeline-config.json')
    runtime_hashes = copy_runtime(source_root, output/'scripts')
    if requirements is not None:
        copy_resource(requirements, output/'requirements.txt')
        requirements_source = dict(path=str(Path(requirements).resolve()), sha256=digest(requirements), method='provided actual environment freeze')
    else:
        freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], check=True, capture_output=True, text=True)
        with (output/'requirements.txt').open('x') as stream:
            stream.write(freeze.stdout)
        requirements_source = dict(method='current interpreter pip freeze', interpreter=sys.executable)
    evidence = output/'evidence'
    reserve_output(evidence)
    for source, destination in ((lock_path, evidence/lock_path.name),
                                (Path(str(lock_path)+'.sha256'), evidence/(lock_path.name+'.sha256')),
                                (Path(str(variant['checkpoint'])+'.sha256'), evidence/'source-checkpoint.pt.sha256'),
                                (Path(variant['validation_metrics']), evidence/'selected-validation-metrics.json'),
                                (predictions_path(variant), evidence/'selected-development-predictions.json'),
                                (Path(variant['validation_cache']), evidence/'selected-validation-cache-manifest.json')):
        copy_resource(source, destination)
        if digest(source) != digest(destination):
            raise ValueError('Evidence changed during copy')
    restored, restored_characters = load_model(model_dir, 'cpu')
    before_state, after_state = original.state_dict(), restored.state_dict()
    tensors_equal = (characters == restored_characters and set(before_state) == set(after_state)
                     and all(value.dtype == after_state[key].dtype and value.shape == after_state[key].shape
                             and torch.equal(value, after_state[key]) for key, value in before_state.items()))
    if not tensors_equal:
        raise ValueError('HF reload changed state tensors or characters')
    original.to(device).eval()
    restored.to(device).eval()
    comparisons, exported_predictions = [], []
    data = Path(payload['data']).resolve()
    for index, row in enumerate(rows):
        path = (data/row['image']).resolve()
        if not path.is_relative_to(data) or digest(path) != row['id']:
            raise ValueError('VAL image path/file SHA mismatch')
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('VAL original image cannot be decoded')
        before = predict_image(original, characters, image, row['target_mode'], pipeline, device=device)
        after = predict_image(restored, restored_characters, image, row['target_mode'], pipeline, device=device)
        original_fields = {key: before[key] for key in FIELDS}
        exported_fields = {key: after[key] for key in FIELDS}
        if original_fields != exported_fields or original_fields != expected[row['id']]:
            raise ValueError('Original/export/selected prediction mismatch: '+row['id'])
        comparisons.append(dict(id=row['id'], original_equals_export=True, original_equals_selected=True, export_equals_selected=True))
        exported_predictions.append(dict(id=row['id'], split='val', **exported_fields))
        if index == 0:
            copy_resource(path, output/'example.png')
            write_json(output/'example-result.json', after)
            write_json(output/'example-info.json', dict(id=row['id'], split='val', image_sha256=digest(path),
                target_mode=row['target_mode'], text_truth=row['text'], colors_truth=row['colors'], answer_truth=row['truth_answer'],
                stored_target_color=row.get('stored_target_color'), stored_answer=row.get('stored_answer'),
                note='Original development VAL example; business question mode uses explicit/legacy question metadata, literal colors unchanged'))
    # Revalidate locked bytes and selection after inference, before certification.
    load_selected_lock(lock_path)
    for name, value in runtime_hashes.items():
        if digest(source_root/name) != value or digest(output/'scripts'/name) != value:
            raise ValueError('Runtime sources changed during export')
    provenance = dict(selected_variant=variant, selection_lock_sha256=digest(lock_path),
        source_checkpoint_sha256=checkpoint_sha, source_checkpoint_retained=variant['checkpoint'],
        pt_and_adam_copied=False, optimizer_preserved_at_source=True,
        truth_version=dict(data=str(data), annotations_sha256=cache['annotations_sha256'], frozen_manifest_sha256=cache['frozen_manifest_sha256']),
        selected_validation_metrics=metrics, final_real_test_evaluated=False, synthetic_test_evaluated=False,
        question_modes=dict(all='all characters regardless of literal colors', black='literal black characters only'),
        confidence='uncalibrated model/color score, not a probability of correctness',
        preprocessing=dict(channel_order='bgr', height=48, padded_width=320, normalization='value / 127.5 - 1', right_padding=0),
        requirements=requirements_source, runtime_sources_sha256=runtime_hashes,
        exporter_sha256=digest(Path(__file__)), tested_device=device)
    write_json(output/'provenance.json', provenance)
    write_json(output/'validation-predictions.json', exported_predictions)
    val_metric = json.dumps(metrics['val'], ensure_ascii=False)
    example_mode = rows[0]['target_mode']
    command = f'python scripts/full_data_predict.py --model model --pipeline-config pipeline-config.json --image example.png --target-color {example_mode} --device cpu'
    zh = f'''完整数据模型独立推理包

运行：\n{command}

依赖环境见requirements.txt。model为HF safetensors推理权重；原PT及Adam仍保留在来源目录，本包不提供训练恢复。
Mac GPU使用--device mps，CPU使用--device cpu。传入原始彩色图和实际题目模式；也可以--prompt传入官网题目提示来替换--target-color。
all返回完整文字；black仅返回真正黑色文字。confidence是未校准分数，不是实际正确概率。
example-info.json记录原VAL示例、题目模式及真值。selected验证数据版本见provenance.json。
所选候选的开发VAL指标（原样复制）：{val_metric}
本次导出只验证推理等价，不评估最终真实TEST或合成TEST。准确率以单独的冻结留出集报告为准；VAL参与模型选择，不能等同官网发票查验成功率。
'''
    en = f'''Standalone full-data inference bundle

Run:\n{command}

requirements.txt records the environment. model contains HF safetensors inference weights. Source PT/Adam remain unchanged; this bundle is not a training-resume checkpoint.
Use --device mps for the Mac GPU or --device cpu for CPU inference. Supply the original color image and its question mode; --prompt accepts the website question text in place of --target-color.
all returns all characters; black selects literal black characters. Confidence is an uncalibrated score, not probability of correctness.
example-info.json records the original VAL example and ground truth; provenance.json identifies the selected truth version.
Selected development VAL metrics (copied without refitting): {val_metric}
This export certifies inference parity and does not evaluate final real or synthetic TEST. Accuracy is reported separately on the locked holdout; development VAL is not an online invoice-verification success rate.
'''
    for name, text in (('README.zh-CN.md', zh), ('README.en.md', en)):
        with (output/name).open('x', encoding='utf-8') as stream:
            stream.write(text)
    # No earlier path writes verified:true. Any failure leaves an uncertified partial bundle.
    certify_bundle(output, dict(verified=True, selected_variant=variant['id'], device=device,
        all_model_tensors_bitwise_equal=True, state_tensors=len(before_state), characters_equal=True,
        validation_images=len(rows), compared_fields=list(FIELDS), validation_comparisons=comparisons,
        selected_predictions_sha256=digest(predictions_path(variant)), test_evaluated=False))
    return dict(bundle=str(output), verified=True, validation_images=len(rows), selected_variant=variant['id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--requirements', type=Path)
    args = parser.parse_args()
    print(json.dumps(export_bundle(args.lock, args.out, device=args.device, requirements=args.requirements), ensure_ascii=False))


if __name__ == '__main__':
    main()
