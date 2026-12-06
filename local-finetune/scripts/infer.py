"""Strict dynamic CPU inference and per-image exact/CER evaluation."""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/PaddleOCR-src'
sys.path.insert(0, str(SOURCE))
import cv2
import numpy as np
import paddle
import yaml
from rapidfuzz.distance import Levenshtein
from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process
from ppocr.data.imaug.rec_img_aug import RecResizeImg
from colors import filter_color
from evaluation_data import read_records


def load(weights):
    paddle.set_device('cpu')
    config = yaml.safe_load((SOURCE / 'configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml').read_text())
    g = config['Global']
    g['character_dict_path'] = str(SOURCE / 'ppocr/utils/dict/ppocrv5_dict.txt')
    decoder = build_post_process(config['PostProcess'], g)
    count = len(decoder.character)
    config['Architecture']['Head']['out_channels_list'] = dict(CTCLabelDecode=count, NRTRLabelDecode=count + 3)
    model = build_model(config['Architecture'])
    params = paddle.load(str(weights))
    expected = model.state_dict()
    if set(params) != set(expected) or any(list(params[k].shape) != list(expected[k].shape) for k in expected):
        raise ValueError('weights do not match the unchanged upstream architecture and dictionary')
    model.set_state_dict(params)
    model.eval()
    return model, decoder


def predict(model, decoder, paths, batch=8, target_colors=None):
    resize = RecResizeImg(image_shape=[3, 48, 320])
    results = []
    for start in range(0, len(paths), batch):
        arrays, present = [], []
        for i, path in enumerate(paths[start:start + batch], start):
            im = cv2.imread(str(path))
            if im is None:
                raise ValueError('unreadable image: ' + str(path))
            keep = True
            if target_colors:
                im, keep = filter_color(im, target_colors[i])
            arrays.append(resize({'image': im})['image'])
            present.append(keep)
        with paddle.no_grad():
            output = model(paddle.to_tensor(np.stack(arrays), dtype='float32'))
        decoded = decoder(output)
        for (text, confidence), keep in zip(decoded, present):
            results.append(dict(text=text, confidence=float(confidence),
                                status='suggested' if keep else 'needs_review', mask_present=keep))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--kind', choices=['synthetic', 'real', 'historical', 'reviewed'], required=True)
    p.add_argument('--split', choices=['train', 'val', 'test', 'all'], default='val')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--target', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    records = read_records(a.data, a.kind, a.split)
    if a.target and any('view' in r for r in records):
        p.error('derived images already encode the color view; omit --target')
    paths = [a.data / r['image'] for r in records]
    colors = [(r.get('color_instruction') or r.get('target_color') or r['requested_colors'][0]) for r in records] if a.target else None
    started = time.perf_counter()
    model, decoder = load(a.weights)
    predictions = predict(model, decoder, paths, a.batch, colors)
    scored, exact, edit, chars = 0, 0, 0, 0
    with (a.output / 'predictions.jsonl').open('w') as f:
        for row, pred in zip(records, predictions):
            if a.kind == 'real':
                truth = None
            elif a.kind == 'historical':
                truth = row.get('expected_target' if a.target else 'expected_all')
            else:
                truth = row['answer'] if a.target else row['text']
            if truth is not None:
                scored += 1
                exact += truth == pred['text']
                edit += Levenshtein.distance(truth, pred['text'])
                chars += len(truth)
            f.write(json.dumps(dict(id=row.get('id', row.get('sha256')), image=row['image'],
                                   truth=truth, truth_status=row.get('truth_status', 'unlabelled'),
                                   **pred), ensure_ascii=False) + '\n')
    report = dict(kind=a.kind, split=a.split, target=a.target, count=len(records), scored=scored,
        exact=exact, accuracy=exact/scored if scored else None, cer=edit/chars if chars else None,
        seconds=time.perf_counter()-started, weights=str(a.weights),
        weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        warning='Synthetic and historical bundled labels do not measure current real-world accuracy.')
    (a.output / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
