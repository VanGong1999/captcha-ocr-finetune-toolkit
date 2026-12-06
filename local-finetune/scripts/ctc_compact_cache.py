"""CPU-only compact probabilities for specified CTC filters and per-frame top-k.

This preserves that retained beam search and Viterbi alignment of its candidate
tokens. It is NOT a lossless representation of unrestricted, unpruned CTC.
No model, device, external data, or files are accessed; no renormalization.
"""
import hashlib
import json
from numbers import Integral

import numpy as np


def _probabilities(value):
    try:
        p = np.asarray(value)
        if p.dtype.kind not in 'fiu':
            raise ValueError('probabilities must be real numbers')
        p = p.astype(np.float64, copy=False)
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid probabilities') from exc
    if p.ndim != 2 or p.shape[1] < 1:
        raise ValueError('expected T×C probabilities with C >= 1')
    if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError('probabilities must be finite and within [0, 1]')
    if not np.allclose(p.sum(axis=1), 1, rtol=1e-5, atol=1e-5):
        raise ValueError('probability rows must sum to one')
    return p


def pack_ctc(probabilities, allowed_sets, top_k=16):
    """Keep blank and the union of positive per-frame/filter top-k token IDs.

    ``allowed_sets`` is an iterable of original-class-index iterables. Blank 0
    is implicit in every filter; duplicates and ordering do not matter. Each
    filter's nonblank tokens rank by descending probability then original ID.
    Selected columns retain their ORIGINAL values at ALL frames (float64,
    matching the candidate decoder/aligner). No pruning or normalization is
    applied to those columns after selection. Empty time or no filters retains
    only blank; a filter with no nonblank indices is valid.

    Returns sorted original ``indices``, T×K ``probabilities``, T ``tail_mass``
    summed directly over omitted columns, ``original_classes``, ``top_k``, and
    ``allowed_set_hashes`` in input-filter order. Hashes are SHA256 of ASCII
    compact JSON sorted unique indices INCLUDING implicit blank, e.g. [0,1].
    The result owns its arrays and does not alias the input.

    Exactness requires decoding with these filters and this top_k (or a smaller
    top_k), mapping original IDs to compact IDs and excluding the dummy column.
    Pruning diagnostic flags may differ after omitted classes are removed.
    Alignments are exact only for targets made from retained tokens; candidate
    tokens from the specified search meet that condition.
    """
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    p = _probabilities(probabilities)
    classes = p.shape[1]
    try:
        filters = list(allowed_sets)
    except TypeError as exc:
        raise ValueError('allowed_sets must be an iterable of index iterables') from exc
    keep = np.zeros(classes, dtype=bool)
    keep[0] = True
    hashes = []
    for values in filters:
        try:
            items = list(values)
        except TypeError as exc:
            raise ValueError('each allowed set must be an iterable of indices') from exc
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
               or i < 0 or i >= classes for i in items):
            raise ValueError('allowed set contains an invalid original class index')
        allowed = sorted({0, *(int(i) for i in items)})
        encoded = json.dumps(allowed, separators=(',', ':')).encode('ascii')
        hashes.append(hashlib.sha256(encoded).hexdigest())
        nonblank = np.asarray(allowed[1:], dtype=np.int64)
        for row in p:
            positive = nonblank[row[nonblank] > 0]
            ranked = np.lexsort((positive, -row[positive]))
            keep[positive[ranked[:top_k]]] = True
    indices = np.flatnonzero(keep)
    return {'indices': indices, 'probabilities': p[:, indices].copy(),
            'tail_mass': p[:, ~keep].sum(axis=1), 'original_classes': classes,
            'top_k': int(top_k), 'allowed_set_hashes': hashes}


def compact_ctc(record):
    """Append a dummy omitted-mass column to a record returned by pack_ctc.

    Use characters=[original_chars[i] for i in record['indices']] +
    ['__omitted_mass__']. ALWAYS exclude the last column from beam filters and
    alignment targets. Map original allowed IDs and target IDs to their offsets
    in record['indices']; missing allowed IDs are omitted, missing targets are
    unsupported. Dummy mass is only for preserving input row sums, never a CTC
    token. The returned matrix is independent of the record arrays. With the
    accepted row-sum tolerance an aggregate tail can slightly exceed 1; it is
    returned unchanged (consumers with strict per-column bounds may reject it).
    """
    try:
        retained = np.asarray(record['probabilities'])
        tail = np.asarray(record['tail_mass'])
        if retained.ndim != 2 or retained.shape[1] < 1 or tail.shape != (retained.shape[0],):
            raise ValueError('record must contain T×K probabilities and T tail_mass')
        if retained.dtype.kind not in 'fiu' or tail.dtype.kind not in 'fiu':
            raise ValueError('record probabilities must be real numbers')
        result = np.column_stack((retained, tail)).astype(np.float64, copy=False)
        if not np.all(np.isfinite(result)) or np.any(result < 0) or np.any(retained > 1):
            raise ValueError('invalid record probabilities')
        if not np.allclose(result.sum(axis=1), 1, rtol=1e-5, atol=1e-5):
            raise ValueError('record probability rows must sum to one')
        return result
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError('invalid compact CTC record') from exc
