"""Create a versioned suggestion file; never writes human annotations."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from infer import ROOT, load, RecResizeImg, paddle, cv2, np
from rapidfuzz.distance import Levenshtein
from proposals import ctc_spans, suggest_colors


def propose(model, decoder, rows, data, batch=8):
    resize = RecResizeImg(image_shape=[3, 48, 320])
    results = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        images = [cv2.imread(str(data / row['image'])) for row in chunk]
        if any(im is None for im in images):
            raise ValueError('missing image')
        resized = [resize({'image': im}) for im in images]
        with paddle.no_grad():
            probabilities = model(paddle.to_tensor(np.stack([r['image'] for r in resized]), dtype='float32')).numpy()
        for row, image, normalized, output in zip(chunk, images, resized, probabilities):
            spans = ctc_spans(output, decoder.character, image.shape[1], round(normalized['valid_ratio'] * 320))
            color_data = suggest_colors(image, spans)
            text = ''.join(s['text'] for s in spans)
            flags = []
            if not 4 <= len(text) <= 6:
                flags.append('字符数量异常，可能漏字或多字')
            if any(s['confidence'] < .7 for s in spans) or not spans:
                flags.append('文字置信度低，请逐字核对')
            if any(c['uncertain'] for c in color_data):
                flags.append('部分颜色不确定，请核对逐字颜色')
            results.append(dict(id=row['id'], text=text, raw_text=''.join(s['raw_text'] for s in spans),
                colors=[c['color'] for c in color_data], status='suggested',
                confidence=float(np.mean([s['confidence'] for s in spans])) if spans else 0.,
                characters=[{**s, **c} for s, c in zip(spans, color_data)], warnings=flags,
                case_policy='ASCII letters normalized to uppercase', image_sha256=row['id']))
        if len(rows) > 100 and start % 80 == 0:
            print(f'generated {min(start + batch, len(rows))}/{len(rows)}', flush=True)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT / 'data/real-v1')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads((a.data / 'manifest.json').read_text())
    labels = {}
    for line in (a.data / 'annotations.jsonl').read_text().splitlines():
        human = json.loads(line)
        labels[human['id']] = human
    (a.output / 'annotations-at-start.jsonl').write_bytes((a.data / 'annotations.jsonl').read_bytes())
    # Model selection uses reviewed TRAIN rows only. Never use the frozen test labels.
    calibration = [r for r in rows if r['split'] == 'train' and labels.get(r['id'], {}).get('status') == 'reviewed']
    candidates = [ROOT / 'models/PP-OCRv5_mobile_rec_pretrained.pdparams', ROOT / 'runs/frozen-bn-warmup/best_accuracy.pdparams']
    diagnostics = []
    for weight in candidates:
        model, decoder = load(weight)
        trial = propose(model, decoder, calibration, a.data)
        errors = sum(Levenshtein.distance(labels[r['id']]['text'].upper(), r['text']) for r in trial)
        chars = sum(len(labels[r['id']]['text']) for r in trial)
        exact = sum(labels[r['id']]['text'].upper() == r['text'] for r in trial)
        info = dict(weights=str(weight), sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                    calibration_split='train', samples=len(trial), exact=exact, cer=errors/chars if chars else 1.,
                    note='exploratory selection for annotation assistance; not held-out accuracy')
        diagnostics.append(info)
        (a.output / (weight.parent.name + '-calibration.json')).write_text(json.dumps(dict(summary=info, predictions=trial),ensure_ascii=False,indent=2))
        print(json.dumps(info), flush=True)
        del model
    selected = min(diagnostics, key=lambda r: r['cer'])
    model, decoder = load(Path(selected['weights']))
    pending = [r for r in rows if r['id'] not in labels]
    started = time.perf_counter()
    results = propose(model, decoder, pending, a.data)
    with (a.output / 'proposals.jsonl').open('w') as f:
        for record in results:
            record['weights_sha256'] = selected['sha256']
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    report = dict(suggestions=len(results), selected=selected, candidates=diagnostics,
                  human_annotations_at_start=len(labels), human_annotations_modified=False,
                  seconds=time.perf_counter()-started,
                  policy='suggested only; explicit human save required before training export')
    (a.output / 'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2), flush=True)
