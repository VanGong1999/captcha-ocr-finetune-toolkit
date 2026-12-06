"""Optional CPU-only CTC prefix beam candidate decoder (NumPy, no model I/O).

Scores sum retained CTC path probabilities, never language-model scores. A finite
beam or per-frame top_k can omit paths and change ranking; no accuracy improvement
is promised. This module is intentionally disconnected from training/inference.
"""
from math import inf, log
from numbers import Integral

import numpy as np

_ASCII_UPPER = str.maketrans('abcdefghijklmnopqrstuvwxyz', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def decode_ctc_beam(probabilities, characters, *, beam_width=8, top_k=16,
                    allowed_indices=None, lengths=None):
    """Decode one T×C probability matrix, with blank at token index zero.

    Rows must sum to one (rtol/atol 1e-5); filtering never renormalizes them.
    ``top_k`` counts positive allowed *nonblank* tokens per frame, with blank
    always considered separately. Prefixes are token-index tuples, preserving
    distinct raw tokens such as y/Y until decoding is complete. ASCII lowercase
    is then uppercased and equal canonical texts have their masses summed.

    ``lengths`` is a nonempty collection of allowed output character lengths,
    applied only to final canonical candidates. If none match, return the best
    legal surviving candidate with status='length_fallback'. It cannot recover
    prefixes already pruned. ``raw_text`` is the strongest raw prefix for the
    selected canonical candidate, whose merged score is ``log_probability``.
    ``raw_candidates`` exposes individual token prefixes and scores; ``candidates``
    exposes canonical scores. Neither score is a normalized confidence estimate.
    An impossible filtered search returns status='no_valid_path', no candidates,
    empty text and log_probability=-inf. Empty T has the one empty path (mass 1).

    Invalid input raises ValueError. No files, labels, model, or device are read.
    """
    for name, value in [('beam_width', beam_width), ('top_k', top_k)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    try:
        p = np.asarray(probabilities)
        if p.dtype.kind not in 'fiu':
            raise ValueError('probabilities must be real numbers')
        p = p.astype(np.float64, copy=False)
        chars = list(characters)
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid probabilities or characters') from exc
    if p.ndim != 2 or p.shape[1] < 1 or len(chars) != p.shape[1]:
        raise ValueError('expected T×C probabilities and C characters including blank')
    if any(not isinstance(c, str) or (i > 0 and not c) for i, c in enumerate(chars)):
        raise ValueError('characters must be strings with nonempty nonblank tokens')
    if len(set(chars[1:])) != len(chars[1:]):
        raise ValueError('nonblank character tokens must be unique')
    if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError('probabilities must be finite and within [0, 1]')
    if not np.allclose(p.sum(axis=1), 1, rtol=1e-5, atol=1e-5):
        raise ValueError('probability rows must sum to one')

    def integer_set(values, name, upper=None):
        try:
            items = list(values)
        except TypeError as exc:
            raise ValueError(f'{name} must be an iterable of integers') from exc
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral)
               or x < 0 or (upper is not None and x >= upper) for x in items):
            raise ValueError(f'{name} contains an invalid integer')
        return set(int(x) for x in items)

    allowed = set(range(p.shape[1])) if allowed_indices is None else integer_set(
        allowed_indices, 'allowed_indices', p.shape[1])
    allowed.add(0)
    wanted_lengths = None if lengths is None else integer_set(lengths, 'lengths')
    if wanted_lengths == set():
        raise ValueError('lengths must not be empty')

    # Each prefix carries separate masses for paths ending blank / nonblank.
    beam = {(): (0.0, -inf)}
    top_k_pruned = beam_pruned = False
    for row in p:
        tokens = sorted((i for i in allowed if i and row[i] > 0), key=lambda i: (-row[i], i))
        if len(tokens) > top_k:
            top_k_pruned = True
        tokens = tokens[:top_k]
        next_beam = {}

        def add(prefix, state, score):
            if score == -inf:
                return
            masses = next_beam.setdefault(prefix, [-inf, -inf])
            masses[state] = float(np.logaddexp(masses[state], score))

        for prefix, (blank, nonblank) in beam.items():
            total = float(np.logaddexp(blank, nonblank))
            if row[0] > 0:
                add(prefix, 0, total + log(float(row[0])))
            for token in tokens:
                score = log(float(row[token]))
                if prefix and token == prefix[-1]:
                    # Adjacent equal path tokens collapse to the existing prefix;
                    # a new identical output token requires a preceding blank.
                    add(prefix, 1, nonblank + score)
                    add(prefix + (token,), 1, blank + score)
                else:
                    add(prefix + (token,), 1, total + score)
        ordered = sorted(next_beam.items(), key=lambda item: (
            -float(np.logaddexp(*item[1])), item[0]))
        if len(ordered) > beam_width:
            beam_pruned = True
        beam = dict(ordered[:beam_width])

    raw_candidates = []
    for prefix, masses in beam.items():
        raw = ''.join(chars[i] for i in prefix)
        raw_candidates.append({'text': raw.translate(_ASCII_UPPER), 'raw_text': raw,
                               'token_indices': list(prefix),
                               'log_probability': float(np.logaddexp(*masses))})
    raw_candidates.sort(key=lambda c: (-c['log_probability'], c['token_indices']))
    grouped = {}
    for raw in raw_candidates:
        text = raw['text']
        if text not in grouped:
            grouped[text] = {**raw, 'raw_variants': [raw]}
        else:
            grouped[text]['log_probability'] = float(np.logaddexp(
                grouped[text]['log_probability'], raw['log_probability']))
            grouped[text]['raw_variants'].append(raw)
    candidates = sorted(grouped.values(), key=lambda c: (-c['log_probability'], c['text']))
    matching = [c for c in candidates if wanted_lengths is None or len(c['text']) in wanted_lengths]
    fallback = bool(candidates and not matching)
    selected = (matching or candidates or [{}])[0]
    return {
        'text': selected.get('text', ''), 'raw_text': selected.get('raw_text', ''),
        'log_probability': selected.get('log_probability', -inf),
        'status': 'no_valid_path' if not candidates else ('length_fallback' if fallback else 'ok'),
        'length_constraint_satisfied': None if wanted_lengths is None else bool(matching),
        'length_fallback': fallback, 'candidates': candidates, 'raw_candidates': raw_candidates,
        'approximate': top_k_pruned or beam_pruned,
        'top_k_pruned': top_k_pruned, 'beam_pruned': beam_pruned,
        'beam_width': int(beam_width), 'top_k': int(top_k),
        'allowed_indices': sorted(allowed),
        'lengths': None if wanted_lengths is None else sorted(wanted_lengths),
        'score_semantics': 'log sum of retained original CTC path probabilities',
    }
