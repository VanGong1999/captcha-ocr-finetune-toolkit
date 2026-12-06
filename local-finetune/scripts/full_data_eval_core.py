"""Pure CPU helpers for a future val-only compact-CTC candidate evaluation.

All inputs are explicit in-memory values. No image, model, annotation, or data
file is opened. This module does not change any existing evaluation entry point.
"""
from copy import deepcopy
from numbers import Integral, Real

import numpy as np

from ctc_beam_candidate import decode_ctc_beam
from ctc_compact_cache import compact_ctc
from ctc_force_align_candidate import force_align_ctc
from tax_captcha import answer_for, requested_mode

_UPPER = str.maketrans('abcdefghijklmnopqrstuvwxyz', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def canonical_record(row):
    """Copy metadata and derive business truth without changing literal text/colors.

    Old collector requested_colors=['black'] means ALL, even when a human stored
    target_color='black'. Explicit requested_modes=['black'] means literal black.
    Stored target_color/answer remain available for auditing, never truth choice.
    """
    result = deepcopy(row)
    mode = requested_mode(row)
    result.update(target_mode=mode, truth_answer=answer_for(row['text'], row['colors'], mode),
                  stored_target_color=deepcopy(row.get('target_color')),
                  stored_answer=deepcopy(row.get('answer')))
    return result


def prediction_from_cache(packed, characters, *, method='greedy', allowed_indices=None,
                          lengths=None, original_width, resized_width, padded_width=320,
                          beam_width=8, top_k=16):
    """Decode compact CTC, rebuilding spans for the selected raw token sequence.

    allowed_indices refer to ORIGINAL class IDs. Blank is implicit; the appended
    omitted-mass dummy is excluded from every search and target. Cache must have
    been packed for the selected filter and a top_k >= this search's top_k;
    discarded columns cannot be recovered. Missing allowed original IDs are
    omitted when mapping to compact columns.

    Greedy collapse operates on raw IDs before ASCII uppercase conversion. Beam
    selects canonical text, takes its strongest raw variant, then performs a NEW
    Viterbi alignment; old greedy color/spans must never be reused for new text.
    This function returns no colors. Confidence is the arithmetic mean original
    emission probability over nonblank aligned frames, not calibrated certainty.
    Span steps are time indices and center_x is clipped to [0, original_width-1].
    """
    if method not in ('greedy', 'beam'):
        raise ValueError('method must be greedy or beam')
    for name, width in [('original_width', original_width), ('resized_width', resized_width),
                        ('padded_width', padded_width)]:
        if isinstance(width, (bool, np.bool_)) or not isinstance(width, Real) or not np.isfinite(width) or width <= 0:
            raise ValueError(f'{name} must be a positive finite number')
    if resized_width > padded_width:
        raise ValueError('resized_width cannot exceed padded_width')
    try:
        chars = list(characters)
        ids = list(packed['indices'])
        original_classes = packed['original_classes']
    except (TypeError, KeyError) as exc:
        raise ValueError('invalid cache metadata or characters') from exc
    if (isinstance(original_classes, (bool, np.bool_)) or not isinstance(original_classes, Integral)
            or original_classes < 1 or len(chars) != original_classes):
        raise ValueError('characters must match original_classes')
    if any(not isinstance(char, str) or (i > 0 and not char) for i, char in enumerate(chars)):
        raise ValueError('characters must be strings with nonempty nonblank tokens')
    if len(set(chars[1:])) != len(chars[1:]):
        raise ValueError('nonblank character tokens must be unique')
    if (not ids or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
                      or i < 0 or i >= original_classes for i in ids)
            or ids[0] != 0 or ids != sorted(set(ids))):
        raise ValueError('cache indices must be unique, ascending original IDs beginning with blank 0')
    p = compact_ctc(packed)
    if len(ids) != p.shape[1] - 1:
        raise ValueError('cache indices and retained probabilities disagree')
    if np.any(p > 1):
        raise ValueError('compact probabilities must be within [0,1]')
    if allowed_indices is None:
        allowed = set(range(original_classes))
    else:
        try:
            values = list(allowed_indices)
        except TypeError as exc:
            raise ValueError('allowed_indices must be an integer iterable') from exc
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
               or i < 0 or i >= original_classes for i in values):
            raise ValueError('invalid original allowed index')
        allowed = set(values)
    allowed.add(0)
    compact_allowed = [i for i, original in enumerate(ids) if original in allowed]
    compact_chars = [chars[i] for i in ids]
    dummy = '__CTC_OMITTED_MASS__'
    while dummy in compact_chars:
        dummy += '_'
    compact_chars.append(dummy)
    wanted = None
    if lengths is not None:
        try:
            values = list(lengths)
        except TypeError as exc:
            raise ValueError('lengths must be an integer iterable') from exc
        if not values or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or i < 0 for i in values):
            raise ValueError('lengths must be nonempty nonnegative integers')
        wanted = set(values)
    status = 'ok'
    spans = []
    emission_values = []
    extra = {}
    if method == 'greedy':
        best = np.asarray(compact_allowed)[np.argmax(p[:, compact_allowed], axis=1)]
        # If every allowed emission is zero at one frame, there is no legal path.
        if any(p[t, token] == 0 for t, token in enumerate(best)):
            return {'text': '', 'raw_text': '', 'spans': [], 'confidence': 0.0, 'status': 'no_valid_path'}
        previous = None
        for t, token in enumerate(best):
            token = int(token)
            if token != 0:
                if token != previous:
                    spans.append({'token_index': int(ids[token]), 'raw_text': compact_chars[token],
                                  'text': compact_chars[token].translate(_UPPER), 'steps': []})
                spans[-1]['steps'].append(t)
            previous = token
        raw = ''.join(span['raw_text'] for span in spans)
        text = raw.translate(_UPPER)
        if wanted is not None and len(text) not in wanted:
            status = 'length_fallback'
    else:
        result = decode_ctc_beam(p, compact_chars, beam_width=beam_width, top_k=top_k,
                                 allowed_indices=compact_allowed, lengths=None if wanted is None else sorted(wanted))
        if result['status'] == 'no_valid_path':
            return {'text': '', 'raw_text': '', 'spans': [], 'confidence': 0.0, 'status': 'no_valid_path'}
        selected = next(c for c in result['candidates'] if c['text'] == result['text'])
        # canonical grouping preserves the strongest raw variant as representative.
        target = selected['token_indices']
        aligned = force_align_ctc(p, target)
        if aligned['status'] != 'ok':
            return {'text': '', 'raw_text': '', 'spans': [], 'confidence': 0.0, 'status': 'no_valid_path'}
        for span in aligned['spans']:
            token = span['token_index']
            spans.append({'token_index': int(ids[token]), 'raw_text': compact_chars[token],
                          'text': compact_chars[token].translate(_UPPER), 'steps': span['steps']})
        raw, text, status = result['raw_text'], result['text'], result['status']
        extra = {'log_probability': result['log_probability'],
                 'alignment_log_probability': aligned['log_probability'],
                 'approximate': result['approximate']}
    compact_by_original = {int(original): i for i, original in enumerate(ids)}
    for span in spans:
        times = span['steps']
        values = p[times, compact_by_original[span['token_index']]]
        emission_values.extend(float(value) for value in values)
        span['confidence'] = float(np.mean(values))
        center = (float(np.mean(times)) + .5) * padded_width / p.shape[0] * original_width / resized_width
        span['center_x'] = float(np.clip(center, 0, max(0, original_width - 1)))
    return {'text': text, 'raw_text': raw, 'spans': spans,
            'confidence': float(np.mean(emission_values)) if emission_values else 0.0,
            'status': status, **extra}


def _distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, char in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def score_business(rows, predictions):
    """Strict paired counts; ASCII case canonicalized, other characters preserved.

    IDs must be unique and match in order and count. All failures and empty truth
    rows stay in every denominator. business_exact is literal answer equality,
    including empty equality; accepted_exact additionally needs a nonempty answer
    and an accepted status. coverage is accepted nonempty answers / all rows.
    full_cer = summed Levenshtein edits / max(1, summed truth text lengths).
    """
    rows, predictions = list(rows), list(predictions)
    if len(rows) != len(predictions):
        raise ValueError('rows and predictions must have equal length')
    seen = set()
    pairs = []
    for row, pred in zip(rows, predictions):
        if ('id' not in row or 'id' not in pred or row['id'] != pred['id']
                or not isinstance(row['id'], str) or not row['id'] or row['id'] in seen):
            raise ValueError('unique nonempty row IDs must match predictions in order')
        seen.add(row['id'])
        for record, key in [(row, 'text'), (row, 'truth_answer'), (pred, 'full_text'),
                            (pred, 'answer'), (pred, 'status')]:
            if not isinstance(record.get(key), str):
                raise ValueError(f'{key} must be present and be text')
        mode = row.get('target_mode') or requested_mode(row)
        if mode not in ('all', 'black', 'red', 'blue', 'yellow'):
            raise ValueError('unsupported target_mode')
        pairs.append((row, pred, mode))

    def summarize(items):
        n = len(items)
        full_exact = business_exact = accepted_exact = accepted = empty_truth_count = edits = chars = 0
        for row, pred, _ in items:
            truth = row['truth_answer'].translate(_UPPER)
            full_truth = row['text'].translate(_UPPER)
            answer = pred['answer'].translate(_UPPER)
            full_pred = pred['full_text'].translate(_UPPER)
            is_accepted = bool(answer) and pred['status'] not in ('needs_review', 'no_valid_path', 'failed', 'error')
            full_exact += full_truth == full_pred
            business_exact += truth == answer
            accepted_exact += bool(is_accepted and truth == answer)
            accepted += bool(is_accepted)
            empty_truth_count += not truth
            edits += _distance(full_truth, full_pred)
            chars += len(full_truth)
        return {'n': n, 'full_exact': full_exact, 'full_cer': edits / max(1, chars),
                'business_exact': business_exact, 'accepted_exact': accepted_exact,
                'coverage': accepted / n if n else 0.0, 'empty_truth_count': empty_truth_count}

    result = summarize(pairs)
    result['by_mode'] = {mode: summarize([pair for pair in pairs if pair[2] == mode])
                         for mode in sorted({pair[2] for pair in pairs})}
    return result
