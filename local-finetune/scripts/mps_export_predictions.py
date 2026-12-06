"""Export reviewed real TRAIN/VAL full/HSV predictions from a completed MPS run.
Supports v2 actual-record identity and explicitly limited legacy v1 identity.
Synthetic training stages are refused. No training, test image access, label
mutation or model architecture changes.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_export_identity(checkpoint, config, data, records, characters, dictionary=None):
    """CPU-only schema/real-label guard, before allocating a GPU model.

    v2 binds actual consumed record fields/order and decoded pixels. Legacy v1
    preserves its original train/val.txt + dictionary + image hash contract;
    that contract does NOT bind actual record colors/answers/status. We record
    current actual identity for auditing, without claiming v1 trained on it.
    """
    from identity import dataset_identity
    from mps_resume import actual_data_identity
    kind = config.get('data_kind', 'reviewed')
    checkpoint_kind = checkpoint.get('config', {}).get('data_kind', 'reviewed')
    if kind != 'reviewed' or checkpoint_kind != 'reviewed':
        raise ValueError('Only reviewed real train/val export is allowed; synthetic stages cannot masquerade as real')
    if set(records) != {'train', 'val'} or any(not rows for rows in records.values()):
        raise ValueError('Export requires nonempty real train and val records only')
    seen = set()
    for split, rows in records.items():
        for row in rows:
            if row.get('split') != split or row.get('id') in seen:
                raise ValueError('Record split mismatch or duplicate/split leakage')
            seen.add(row['id'])
            if (row.get('kind') == 'synthetic' or row.get('label_source') == 'generator'
                    or row.get('status') == 'synthesized' or row.get('truth_status') == 'synthesized'
                    or not (row.get('status') == 'reviewed' or row.get('truth_status') == 'reviewed')):
                raise ValueError('Only reviewed real labels are exportable, not synthetic/generated records')
    actual = actual_data_identity(data, records, characters)
    schema = checkpoint.get('schema', 1)
    if schema == 2:
        contract = checkpoint.get('contract', {})
        if contract.get('characters') != characters:
            raise ValueError('v2 checkpoint contract characters mismatch')
        if contract.get('training', {}).get('data_kind', 'reviewed') != 'reviewed':
            raise ValueError('v2 synthetic training contract cannot export as reviewed real data')
        expected = actual
        limitation = None
    elif schema == 1 and config.get('checkpoint_schema', 1) == 1:
        if checkpoint.get('characters') != characters:
            raise ValueError('Legacy checkpoint characters mismatch')
        if dictionary is None:
            dictionary = Path(__file__).resolve().parents[1] / 'vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt'
        expected = dataset_identity(data, dictionary)
        limitation = ('Legacy identity binds train/val.txt, dictionary and image hashes only; '
                      'actual consumed record colors/answers/status/order are not bound to training. '
                      'Current actual-record identity is export audit evidence, not proof of legacy training labels.')
    else:
        raise ValueError('Unsupported/inconsistent checkpoint schema for export')
    if checkpoint.get('dataset_identity') != expected:
        raise ValueError('Actual records/pixels/characters identity mismatch' if schema == 2 else 'Legacy lists/images/dictionary identity mismatch')
    return dict(checkpoint_schema=schema, dataset_identity=expected,
                export_actual_records_identity=actual, identity_limitation=limitation, data_kind=kind)


def check_training_prediction_cache(run, epoch, full_predictions, masked_predictions):
    """Optional CPU-only consistency check; absent baseline target cache is valid.

    A complete checkpoint is sufficient for export. Training-time JSONL files
    are extra evidence when retained, never a prerequisite for a legacy run.
    """
    run = Path(run)
    prefix = 'baseline' if epoch == 0 else f'epoch-{epoch:03d}'
    result = {}
    for name, predictions, suffix in [('full', full_predictions, 'validation'),
                                      ('masked', masked_predictions, 'target-validation')]:
        path = run / f'{prefix}-{suffix}.jsonl'
        if not path.is_file():
            result[name] = dict(checked=False, reason='Training-time cache not retained; direct checkpoint inference remains valid', path=str(path))
            continue
        cached = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        exported = {p['id']: p['text'] for p in predictions if p['split'] == 'val'}
        if len(cached) != len(exported) or {p['id'] for p in cached} != set(exported):
            raise ValueError('Training cache and exported validation IDs disagree: ' + name)
        if any(p.get('prediction', p.get('text')) != exported[p['id']] for p in cached):
            raise ValueError('Training cache and exported validation text disagree: ' + name)
        result[name] = dict(checked=True, exact_text_match=True, count=len(cached), path=str(path))
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run', type=Path, required=True)
    a.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data/real-reviewed-20261201-v1')
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--batch', type=int, default=8)
    args = a.parse_args()
    # Guard GPU use and lock selection only after trainer's successful exit.
    if not (args.run / 'exit-code.txt').is_file() or (args.run / 'exit-code.txt').read_text().strip() != '0':
        raise RuntimeError('Training must finish successfully before exporting predictions')
    best_bytes = (args.run / 'best.json').read_bytes()
    best = json.loads(best_bytes)
    config = json.loads((args.run / 'config.json').read_text())
    kind = config.get('data_kind', 'reviewed')
    if kind != 'reviewed':
        raise ValueError('Exporter only accepts reviewed real stages, not synthetic data')
    checkpoint_path = Path(best['checkpoint'])
    checkpoint_sha = sha(checkpoint_path)
    expected_sha = checkpoint_path.with_suffix('.pt.sha256').read_text().split()[0]
    if checkpoint_sha != expected_sha:
        raise ValueError('Checkpoint SHA mismatch')
    if best.get('checkpoint_sha256', checkpoint_sha) != checkpoint_sha:
        raise ValueError('Best manifest checkpoint SHA mismatch')
    args.out.mkdir(parents=True, exist_ok=False)
    import cv2
    import numpy as np
    import torch
    from mps_ocr import load_model, prepare_image, synchronize
    from ctc_tokens import decode_probabilities
    from proposals import ctc_spans
    from colors import filter_color
    from evaluation_data import read_records
    model, characters = load_model(config['model'], device='cpu')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    records = {split: read_records(args.data, kind, split) for split in ['train', 'val']}
    identity_info = validate_export_identity(checkpoint, config, args.data, records, characters)
    if checkpoint['epoch'] != best['epoch']:
        raise ValueError('Checkpoint epoch differs from locked best selection')
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model = model.to('mps').eval()
    rows = [r for split in ['train', 'val'] for r in records[split]]
    images = [cv2.imread(str(args.data / r['image'])) for r in rows]
    if any(im is None for im in images):
        raise ValueError('Unreadable frozen image')
    began = time.time()
    provenance = dict(source_run=str(args.run.resolve()), source_checkpoint=str(checkpoint_path),
                      source_checkpoint_sha256=checkpoint_sha, source_best=best, source_config=config,
                      **identity_info, official_model=config['model'],
                      character_list_sha256=hashlib.sha256(json.dumps(characters, ensure_ascii=False).encode()).hexdigest(),
                      splits={s: sum(r['split'] == s for r in rows) for s in ['train', 'val']},
                      channel_order=config['channel_order'], framework='torch', device='mps',
                      test_images_read=False, frozen_labels_changed=False)
    exported_views = {}
    for masked in [False, True]:
        predictions = []
        for start in range(0, len(rows), args.batch):
            batch_rows = rows[start:start + args.batch]
            batch_images = images[start:start + args.batch]
            arrays, widths, keeps = [], [], []
            for row, image in zip(batch_rows, batch_images):
                view, keep = filter_color(image, row['target_color']) if masked else (image, True)
                array, resized_width = prepare_image(view, config['channel_order'])
                arrays.append(array); widths.append(resized_width); keeps.append(keep)
            with torch.inference_mode():
                probabilities = model(torch.from_numpy(np.stack(arrays)).to('mps')).last_hidden_state.float().cpu().numpy()
            decoded = decode_probabilities(probabilities, characters)
            for row, image, width, keep, output, prediction in zip(batch_rows, batch_images, widths, keeps, probabilities, decoded):
                spans = ctc_spans(output, characters, image.shape[1], width)
                if ''.join(s['text'] for s in spans) != prediction['text']:
                    raise ValueError('CTC span text and standard decoder disagree')
                predictions.append(dict(id=row['id'], image=row['image'], split=row['split'],
                                        target=row['target_color'], truth=row['answer'], full_truth=row['text'],
                                        text=prediction['text'], confidence=prediction['confidence'],
                                        raw_text=prediction['raw_text'], spans=spans, mask_present=keep,
                                        resized_width=width, original_width=image.shape[1]))
        name = 'masked' if masked else 'full'
        exported_views[name] = predictions
        (args.out / (name + '.json')).write_text(json.dumps(predictions, ensure_ascii=False, indent=2))
        print(name, len(predictions), flush=True)
    synchronize('mps')
    del model
    torch.mps.empty_cache()
    if (args.run / 'best.json').read_bytes() != best_bytes:
        raise RuntimeError('Best selection changed after export lock')
    provenance['training_prediction_cache_check'] = check_training_prediction_cache(
        args.run, best['epoch'], exported_views['full'], exported_views['masked'])
    provenance['seconds'] = time.time() - began
    (args.out / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    (args.out / 'export-complete.json').write_text(json.dumps(dict(gpu_released=True, predictions=len(rows), checkpoint_sha256=checkpoint_sha), indent=2))
    print('GPU released; export complete', flush=True)

if __name__ == '__main__':
    main()
