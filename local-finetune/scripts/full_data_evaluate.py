"""Development-only, reproducible model caches and CPU answer experiments.

Only train/val may enter this tool. Final test evaluation requires a separately
locked final evaluator. Neither source annotations nor model files are changed.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import cv2
import numpy as np

from ctc_compact_cache import pack_ctc
from full_data_eval_core import canonical_record, prediction_from_cache, score_business
from tax_captcha import requested_mode
from model_probability_adapter import normalize_model_probabilities,PROBABILITY_POLICY

SCHEMA = 'full-data-inference-cache-v1'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_pack(path):
    with np.load(path, allow_pickle=False) as raw:
        return dict(indices=raw['indices'], probabilities=raw['probabilities'],
                    tail_mass=raw['tail_mass'], original_classes=int(raw['original_classes']),
                    top_k=int(raw['top_k']), allowed_set_hashes=raw['allowed_set_hashes'].tolist())


def load_development_cache(directory, override_path=None):
    directory = Path(directory).resolve()
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported inference cache schema')
    records = manifest['records']
    if not records or any(r['row'].get('split') not in ('train', 'val') for r in records):
        raise ValueError('Development evaluation accepts only train/val rows')
    ids = [r['row']['id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate cached image IDs')
    overrides = {}
    if override_path is not None:
        proposed = json.loads(Path(override_path).read_text())
        if proposed.get('human_confirmed') is not True:
            raise ValueError('Color overrides require explicit human confirmation')
        if (manifest.get('annotations_sha256') and proposed.get('source_annotations_sha256')
                != manifest['annotations_sha256']):
            raise ValueError('Color override source history mismatch')
        for entry in proposed['proposals']:
            ident = entry['id']
            if ident in overrides or ident not in ids:
                raise ValueError('Unknown/duplicate override image ID')
            overrides[ident] = entry['proposed']
    prepared = []
    for entry in records:
        row = dict(entry['row'])
        if row['id'] in overrides:
            patch = overrides[row['id']]
            if patch['text'] != row['text']:
                raise ValueError('Color-only overrides cannot change text')
            row['colors'] = patch['colors']
        row = canonical_record(row)
        image_path = Path(manifest['source_data'])/row['image']
        if digest(image_path) != entry['image_sha256']:
            raise ValueError('Original image bytes changed: ' + row['id'])
        for view in ('full', 'masked'):
            if entry.get(view) is None:
                continue
            relative = Path(entry[view]['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe cache path')
            view_path = directory/relative
            if entry[view].get('sha256') and digest(view_path) != entry[view]['sha256']:
                raise ValueError('Inference cache bytes changed')
        prepared.append((entry, row, image_path))
    return manifest, prepared


def decode_cache(args):
    from color_experiments_generic import DEFAULT_LOCALIZATION, DEFAULT_THRESHOLDS
    from full_data_postprocess import build_business_result, calibrate_business_train
    from full_data_final import runtime_source_hashes
    source_hashes=runtime_source_hashes()
    started = time.perf_counter()
    manifest, prepared = load_development_cache(args.cache, args.overrides)
    if args.top_k > manifest['top_k']:
        raise ValueError('Requested top-k exceeds retained cache top-k')
    if not any(row['split'] == 'train' for _, row, _ in prepared):
        raise ValueError('Training rows required for train-only color calibration')
    args.out.mkdir(parents=True, exist_ok=False)
    method = 'beam' if 'beam' in args.method else 'greedy'
    allowed = manifest['tax_allowed_indices'] if args.method.startswith('tax_') else None
    wanted_lengths = [4, 6] if args.method == 'tax_beam_length' else None
    rows, images, full_predictions, masked_predictions = [], [], [], []
    for index, (entry, row, path) in enumerate(prepared):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('Unreadable original image')
        decoded = []
        for view in ('full', 'masked'):
            info = entry.get(view)
            if info is None:
                decoded.append(None)
                continue
            packed = read_pack(args.cache/info['path'])
            filter_ids = sorted({0, *(allowed if allowed is not None else range(len(manifest['characters'])))})
            filter_hash = hashlib.sha256(json.dumps(filter_ids, separators=(',', ':')).encode('ascii')).hexdigest()
            if (filter_hash not in packed['allowed_set_hashes'] or packed['top_k'] < args.top_k
                    or packed['original_classes'] != len(manifest['characters'])):
                raise ValueError('Cache filter/top-k/vocabulary contract mismatch')
            result = prediction_from_cache(packed, manifest['characters'],
                method=method, allowed_indices=allowed, lengths=wanted_lengths if view == 'full' else None,
                original_width=entry['original_width'], resized_width=info['resized_width'],
                padded_width=manifest['padded_width'], beam_width=args.beam_width, top_k=args.top_k)
            result['mask_present'] = info.get('mask_present', True)
            decoded.append(result)
        rows.append(row); images.append(image)
        full_predictions.append(decoded[0]); masked_predictions.append(decoded[1])
        if (index + 1) % 200 == 0:
            print('decoded', index + 1, '/', len(prepared), flush=True)
    train = [i for i, row in enumerate(rows) if row['split'] == 'train' and row['target_mode'] != 'all']
    grid = [dict(offset=o, radius=r, fraction=f, saturation=150)
            for o, r, f in itertools.product([-4, 0, 4], [6, 9, 12], [.15, .3])]
    if train:
        if any(masked_predictions[i] is None for i in train):
            raise ValueError('Missing target-color inference view')
        fit = calibrate_business_train([images[i] for i in train], [rows[i]['target_mode'] for i in train],
            [full_predictions[i] for i in train], [masked_predictions[i] for i in train],
            [rows[i]['truth_answer'] for i in train], splits=['train'] * len(train), localization_grid=grid)
        config = fit['config']
        (args.out/'calibration.json').write_text(json.dumps(fit, ensure_ascii=False, indent=2))
    else:
        config = dict(localization=DEFAULT_LOCALIZATION, thresholds=DEFAULT_THRESHOLDS)
    predictions = []
    for row, image, full, masked in zip(rows, images, full_predictions, masked_predictions):
        result=build_business_result(image,full,masked,row['target_mode'],config)
        predictions.append(dict(id=row['id'], split=row['split'], full_text=result['full_text'],
            full_colors=result['full_colors'], target_mode=result['target_mode'], answer=result['answer'],
            status=result['status'], selected_view=result['selected_view'],
            text_truth=row['text'], answer_truth=row['truth_answer']))
    report = dict(method=args.method, beam_width=args.beam_width, top_k=args.top_k, config=config,
        calibration_split='train only', cache=str(args.cache.resolve()), cache_manifest_sha256=digest(args.cache/'manifest.json'),
        override_sha256=digest(args.overrides) if args.overrides else None, test_evaluated=False,
        all_rows_included=True, score_policy='exact string; ASCII uppercase; Chinese retained; empty/rejected answers not accepted',
        runtime_sources_sha256=source_hashes,
        seconds=time.perf_counter()-started)
    for split in ('train', 'val'):
        ix = [i for i, row in enumerate(rows) if row['split'] == split]
        report[split] = score_business([rows[i] for i in ix], [predictions[i] for i in ix])
    if runtime_source_hashes()!=source_hashes:
        raise ValueError('Runtime sources changed during validation decoding')
    (args.out/'predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2))
    (args.out/'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def cache_model(args):
    import torch
    from mps_ocr import load_model, prepare_image, synchronize
    from mps_resume import verified_digest
    from evaluation_data import read_records
    from colors import filter_color
    from full_data_final import cache_source_hashes
    rows = [r for split in args.splits for r in read_records(args.data, 'reviewed', split)]
    if any(r['split'] not in ('train', 'val') for r in rows):
        raise ValueError('Development cache accepts only train/val')
    checkpoint_sha = verified_digest(args.checkpoint) if args.checkpoint else None
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'probabilities').mkdir()
    torch.set_num_threads(2)
    model, characters = load_model(args.model, 'cpu')
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        source_chars = state.get('contract', {}).get('characters') if state.get('schema') == 2 else state.get('characters')
        if source_chars != characters:
            raise ValueError('Checkpoint vocabulary mismatch')
        model.load_state_dict(state['model'], strict=True)
        del state
    public = set(args.vocabulary.read_text().splitlines())
    train_chars = {c for r in rows if r['split'] == 'train' for c in r['text']}
    legal = public | train_chars | set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789')
    allowed = [0] + [i for i, c in enumerate(characters) if i and len(c) == 1 and c in legal]
    model.to(args.device).eval()
    manifest = dict(schema=SCHEMA, source_data=str(args.data.resolve()), characters=characters,
        tax_allowed_indices=allowed, top_k=args.top_k, padded_width=320,
        annotations_sha256=digest(args.data/'annotations-snapshot.jsonl'),
        frozen_manifest_sha256=digest(args.data/'frozen-manifest.json'),
        model=str(args.model.resolve()), checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
        checkpoint_sha256=checkpoint_sha, vocabulary_sha256=digest(args.vocabulary),
        tax_vocabulary_policy='Public source vocabulary plus TRAIN-only characters and ASCII alphanumeric',
        preprocessing=dict(height=48, padded_width=320, channel_order='bgr'),
        probability_policy=PROBABILITY_POLICY, records=[], device=args.device)
    manifest['inference_sources_sha256']=cache_source_hashes()
    manifest['model_files_sha256']={p.name:digest(p) for p in args.model.iterdir() if p.is_file() and
        (p.name in ('config.json','preprocessor_config.json') or p.suffix in ('.safetensors','.bin') or p.name.endswith('.index.json'))}
    started = time.perf_counter()
    for start in range(0, len(rows), args.batch):
        chunk = rows[start:start+args.batch]; jobs=[]; entries=[]
        for row in chunk:
            path = args.data/row['image']; image=cv2.imread(str(path))
            if image is None:
                raise ValueError('Missing original image')
            ident = digest(path)
            if ident != row['id']:
                raise ValueError('Image identity mismatch')
            entry = dict(row=row, image_sha256=ident, original_width=image.shape[1], masked=None)
            mode = requested_mode(row)
            for name, view, present in [('full', image, True)] + ([] if mode == 'all' else [('masked', *filter_color(image, mode))]):
                array, width = prepare_image(view, 'bgr')
                relative = Path('probabilities')/(row['id']+'-'+name+'.npz')
                entry[name] = dict(path=relative.as_posix(), resized_width=width, mask_present=bool(present))
                jobs.append((array, entry[name]))
            entries.append(entry)
        with torch.inference_mode():
            probabilities = model(torch.from_numpy(np.stack([j[0] for j in jobs])).to(args.device)).last_hidden_state.float().cpu().numpy()
        for p, (_, info) in zip(probabilities, jobs):
            p=normalize_model_probabilities(p)
            packed = pack_ctc(p, [range(len(characters)), allowed], top_k=args.top_k)
            path = args.out/info['path']; np.savez_compressed(path, **packed); info['sha256'] = digest(path)
        manifest['records'].extend(entries)
        if start % (args.batch*10) == 0:
            print('cached',len(manifest['records']),'/',len(rows),flush=True)
    synchronize(args.device)
    if cache_source_hashes()!=manifest['inference_sources_sha256']:
        raise ValueError('Inference sources changed during model caching')
    manifest['seconds'] = time.perf_counter()-started
    (args.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (args.out/'exit-code.txt').write_text('0\n')
    print(json.dumps(dict(cache=str(args.out),rows=len(rows),seconds=manifest['seconds'],device=args.device)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    cache=sub.add_parser('cache');cache.add_argument('--model',type=Path,required=True);cache.add_argument('--checkpoint',type=Path)
    cache.add_argument('--data',type=Path,required=True);cache.add_argument('--out',type=Path,required=True)
    cache.add_argument('--vocabulary',type=Path,required=True);cache.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    cache.add_argument('--batch',type=int,default=8);cache.add_argument('--top-k',type=int,default=16)
    cache.add_argument('--splits',choices=['train','val'],nargs='+',default=['train','val'])
    decode=sub.add_parser('decode');decode.add_argument('--cache',type=Path,required=True);decode.add_argument('--out',type=Path,required=True)
    decode.add_argument('--method',choices=['greedy','tax_greedy','beam','tax_beam','tax_beam_length'],default='greedy')
    decode.add_argument('--overrides',type=Path);decode.add_argument('--beam-width',type=int,default=8);decode.add_argument('--top-k',type=int,default=16)
    args=parser.parse_args()
    if args.top_k<1 or (args.command=='cache' and args.batch<1) or (args.command=='decode' and args.beam_width<1):
        parser.error('batch, beam width and top-k must be positive')
    if args.command=='cache':cache_model(args)
    else:decode_cache(args)


if __name__=='__main__':
    main()
