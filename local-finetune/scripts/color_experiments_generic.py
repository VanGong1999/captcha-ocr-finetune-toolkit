"""Framework-independent color postprocessing and TRAIN-only calibration.

No Paddle/Torch/model imports or inference. NumPy BGR images must be original,
not masked/resized; CTC spans must use original-image center_x coordinates.
Defaults reproduce the Paddle v1 experiment, and should be recalibrated for a
new checkpoint. All functions return new records and leave their inputs intact.
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
from color_experiments_localize import colorize

DEFAULT_LOCALIZATION = dict(offset=4, radius=6, fraction=.3, saturation=150)
DEFAULT_THRESHOLDS = dict(black=2., red=-.25, blue=-.27, yellow=-2.)
COLORS = ('black', 'red', 'blue', 'yellow')


def _validate(images, target_colors, full_predictions, masked_predictions):
    n = len(images)
    if not all(len(x) == n for x in (target_colors, full_predictions, masked_predictions)):
        raise ValueError('Images, colors and both prediction lists must have equal lengths')
    for image, color, full, masked in zip(images, target_colors, full_predictions, masked_predictions):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError('Expected original uint8 HxWx3 BGR image')
        if color not in COLORS:
            raise ValueError('Unsupported target color: ' + str(color))
        if not {'text', 'confidence', 'spans'} <= full.keys() or not {'text', 'confidence'} <= masked.keys():
            raise ValueError('Full prediction requires text/confidence/spans; masked requires text/confidence')
        if full.get('id') is not None and masked.get('id') is not None and full['id'] != masked['id']:
            raise ValueError('Prediction ID mismatch')
        for span in full['spans']:
            if not {'text', 'confidence', 'center_x'} <= span.keys():
                raise ValueError('Each CTC span requires text/confidence/center_x')


def _localized(image, target_color, full, localization):
    colors = colorize(image, full['spans'], **localization)
    spans = [s for s, c in zip(full['spans'], colors) if c == target_color]
    answer = ''.join(s['text'] for s in spans)
    confidence = float(np.mean([s['confidence'] for s in spans])) if spans else float(full['confidence'])
    return colors, answer, confidence


def postprocess_answers(images, target_colors, full_predictions, masked_predictions,
                        *, localization=None, thresholds=None):
    """Pure postprocessing: return answers and evidence from two cached OCR views.

    full_predictions: list of {text, confidence, spans}, with spans as produced by
    proposals.ctc_spans. masked_predictions: list of {text, confidence} from the
    existing HSV target-color views. Lists must be in the same image order.
    localization/thresholds may be obtained from calibrate_train()['config'].
    """
    _validate(images, target_colors, full_predictions, masked_predictions)
    localization = dict(DEFAULT_LOCALIZATION if localization is None else localization)
    thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
    if any(c not in thresholds for c in target_colors):
        raise ValueError('Missing target color threshold')
    result = []
    for image, color, full, masked in zip(images, target_colors, full_predictions, masked_predictions):
        colors, answer, confidence = _localized(image, color, full, localization)
        use_mask = float(masked['confidence']) - confidence > thresholds[color]
        result.append(dict(answer=masked['text'] if use_mask else answer,
                           view='baseline' if use_mask else 'localized_full',
                           full_text=full['text'], full_colors=colors,
                           localized_answer=answer, localized_confidence=confidence,
                           masked_answer=masked['text'], masked_confidence=float(masked['confidence']),
                           status='experimental_suggestion'))
    return result


def score_answers(truths, predictions, target_colors=None):
    if len(truths) != len(predictions):
        raise ValueError('Truth/prediction length mismatch')
    answers = [p['answer'] if isinstance(p, dict) else p for p in predictions]
    chars = sum(map(len, truths))
    report = dict(n=len(truths), exact=sum(t == p for t, p in zip(truths, answers)),
                  cer=sum(Levenshtein.distance(t, p) for t, p in zip(truths, answers)) / chars if chars else None)
    if target_colors is not None:
        report['by_color'] = {c: dict(n=sum(x == c for x in target_colors), exact=sum(x == c and t == p for x, t, p in zip(target_colors, truths, answers))) for c in COLORS}
    return report


def calibrate_train(images, target_colors, full_predictions, masked_predictions, truths,
                    *, splits, localization_grid=None, masked_eligibility=None):
    """Fit location and confidence gate using explicitly TRAIN-only rows.

    Returns config usable as **result['config'] in postprocess_answers, plus all
    searched train metrics. No validation truths are accepted by this routine.
    """
    _validate(images, target_colors, full_predictions, masked_predictions)
    if not images or len(truths) != len(images) or len(splits) != len(images) or any(s != 'train' for s in splits):
        raise ValueError('Calibration requires nonempty, aligned TRAIN-only rows')
    eligible = [True] * len(images) if masked_eligibility is None else list(masked_eligibility)
    if len(eligible) != len(images) or any(type(x) is not bool for x in eligible):
        raise ValueError('One boolean masked-view eligibility per training row required')
    if localization_grid is None:
        localization_grid = [dict(offset=o, radius=r, fraction=f, saturation=s)
                             for o, r, f, s in itertools.product([-4, 0, 4, 8], [6, 9, 12, 16], [.08, .12, .2, .3], [120, 150])]
    trials = []
    for cfg in localization_grid:
        answers = [_localized(im, c, p, cfg)[1] for im, c, p in zip(images, target_colors, full_predictions)]
        trials.append(dict(config=dict(cfg), train_exact=sum(t == p for t, p in zip(truths, answers)),
                           train_edits=sum(Levenshtein.distance(t, p) for t, p in zip(truths, answers))))
    trials.sort(key=lambda r: (-r['train_exact'], r['train_edits'], abs(r['config']['offset']), r['config']['radius']))
    cfg = trials[0]['config']
    localized = [_localized(im, c, p, cfg) for im, c, p in zip(images, target_colors, full_predictions)]
    gate_trials = []
    thresholds = {}
    for color in COLORS:
        indices = [i for i, c in enumerate(target_colors) if c == color]
        if not indices:
            thresholds[color] = DEFAULT_THRESHOLDS[color]
            continue
        ct = []
        for threshold in [-2] + [round(x, 2) for x in np.arange(-.5, .51, .025)] + [2]:
            answers = [masked_predictions[i]['text'] if eligible[i] and masked_predictions[i]['confidence'] - localized[i][2] > threshold else localized[i][1] for i in indices]
            ct.append(dict(color=color, threshold=threshold,
                           exact=sum(truths[i] == p for i, p in zip(indices, answers)),
                           edits=sum(Levenshtein.distance(truths[i], p) for i, p in zip(indices, answers))))
        ct.sort(key=lambda r: (-r['exact'], r['edits'], -r['threshold']))
        thresholds[color] = ct[0]['threshold']
        gate_trials.extend(ct)
    return dict(config=dict(localization=cfg, thresholds=thresholds), selection_split='train only',
                train_n=len(images), color_counts={c: target_colors.count(c) for c in COLORS},
                localization_trials=trials, gate_trials=gate_trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, required=True, help='JSON list with id/split/text/confidence/spans')
    parser.add_argument('--masked', type=Path, required=True, help='JSON list with id/text/confidence')
    parser.add_argument('--data', type=Path, default=Path('data/real-reviewed-20261201-v1'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--calibrate', action='store_true', help='Fit only TRAIN rows before validation')
    parser.add_argument('--config', type=Path, help='JSON object with localization and thresholds')
    args = parser.parse_args()
    if args.calibrate and args.config:
        parser.error('--calibrate and --config are mutually exclusive')
    args.out.mkdir(parents=True, exist_ok=False)
    full = json.loads(args.full.read_text())
    masked_map = {p['id']: p for p in json.loads(args.masked.read_text())}
    if any(p.get('split') not in ['train', 'val'] for p in full):
        parser.error('Prediction cache must contain only explicit train/val splits')
    from evaluation_data import read_records
    rows_map = {r['id']: r for split in ['train', 'val'] for r in read_records(args.data, 'reviewed', split)}
    rows = [rows_map[p['id']] for p in full]
    if any(r['split'] != p['split'] for r, p in zip(rows, full)):
        parser.error('Prediction split differs from frozen split')
    masked = [masked_map[p['id']] for p in full]
    images = [cv2.imread(str(args.data / r['image'])) for r in rows]
    colors = [r['target_color'] for r in rows]
    config = json.loads(args.config.read_text()) if args.config else dict(localization=DEFAULT_LOCALIZATION, thresholds=DEFAULT_THRESHOLDS)
    if args.calibrate:
        ix = [i for i, r in enumerate(rows) if r['split'] == 'train']
        fit = calibrate_train(*[[x[i] for i in ix] for x in [images, colors, full, masked]],
                              [rows[i]['answer'] for i in ix], splits=['train'] * len(ix))
        config = fit['config']
        (args.out / 'calibration.json').write_text(json.dumps(fit, ensure_ascii=False, indent=2))
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    predictions = postprocess_answers(images, colors, full, masked, **config)
    (args.out / 'predictions.json').write_text(json.dumps([dict(id=r['id'], split=r['split'], truth=r['answer'], target=r['target_color'], **p) for r, p in zip(rows, predictions)], ensure_ascii=False, indent=2))
    metrics = {split: score_answers([r['answer'] for r in rows if r['split'] == split], [p for r, p in zip(rows, predictions) if r['split'] == split], [r['target_color'] for r in rows if r['split'] == split]) for split in ['train', 'val']}
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
