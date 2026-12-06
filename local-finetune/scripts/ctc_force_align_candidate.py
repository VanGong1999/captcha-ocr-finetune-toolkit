"""CPU-only Viterbi CTC alignment for an explicitly supplied raw token sequence.

No model, label, image, file, or GPU is accessed. After a beam candidate changes
text, its raw token sequence needs a new alignment before color extraction. Old
greedy character colors must not be attached to the changed text. This optional
candidate module is not connected to any training or inference entry point.
"""
from math import inf, log
from numbers import Integral

import numpy as np


def force_align_ctc(probabilities, token_indices):
    """Find the most probable CTC path collapsing to ``token_indices``.

    ``probabilities`` is a normalized T×C real matrix (blank token 0).
    ``token_indices`` is a sequence of raw, nonblank integer token IDs. Repeated
    target tokens are separate occurrences and must be separated by a blank.
    Input probability rows must sum to one (rtol/atol 1e-5); no renormalization.

    Return ``status`` ('ok' or 'no_valid_path'), ``log_probability`` (Viterbi
    single-path log probability, not a sum over paths), ``frame_tokens`` and
    ``frame_states``. States index [blank, target[0], blank, target[1], ...].
    Each span has target_position (zero-based occurrence), token_index (raw token
    ID), and steps (zero-based input frames aligned to that occurrence). Blank
    frames belong to no span. These are time-frame indices, not image pixels.
    Ties choose the lower predecessor state and then lower final state.

    Impossible alignments return -inf and empty lists; empty T/empty target has
    one path with log probability zero. Invalid inputs raise ValueError.
    """
    try:
        p = np.asarray(probabilities)
        if p.dtype.kind not in 'fiu':
            raise ValueError('probabilities must be real numbers')
        p = p.astype(np.float64, copy=False)
        target = list(token_indices)
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid probabilities or token_indices') from exc
    if p.ndim != 2 or p.shape[1] < 1:
        raise ValueError('probabilities must have shape T×C with C >= 1')
    if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError('probabilities must be finite and within [0, 1]')
    if not np.allclose(p.sum(axis=1), 1, rtol=1e-5, atol=1e-5):
        raise ValueError('probability rows must sum to one')
    if any(isinstance(token, (bool, np.bool_)) or not isinstance(token, Integral)
           or token < 1 or token >= p.shape[1] for token in target):
        raise ValueError('target token indices must be nonblank integers within C')
    target = [int(token) for token in target]
    impossible = {'status': 'no_valid_path', 'log_probability': -inf,
                  'spans': [], 'frame_states': [], 'frame_tokens': []}
    steps = p.shape[0]
    if steps == 0:
        if target:
            return impossible
        return {'status': 'ok', 'log_probability': 0.0,
                'spans': [], 'frame_states': [], 'frame_tokens': []}
    # No valid path can fit below this bound; reject before allocating O(T*L).
    minimum_steps = len(target) + sum(a == b for a, b in zip(target, target[1:]))
    if minimum_steps > steps:
        return impossible
    state_tokens = [0]
    for token in target:
        state_tokens.extend((token, 0))
    states = len(state_tokens)
    backpointers = np.full((steps, states), -1, dtype=np.int64)
    scores = np.full(states, -inf, dtype=np.float64)
    for state in range(min(2, states)):
        emission = float(p[0, state_tokens[state]])
        if emission > 0:
            scores[state] = log(emission)
    for t in range(1, steps):
        next_scores = np.full(states, -inf, dtype=np.float64)
        for state, token in enumerate(state_tokens):
            emission = float(p[t, token])
            if emission == 0:
                continue
            predecessors = [state]
            if state >= 1:
                predecessors.append(state - 1)
            # Skip over blank only into a *different* nonblank target token.
            if state >= 2 and token != 0 and token != state_tokens[state - 2]:
                predecessors.append(state - 2)
            best = min(predecessors, key=lambda previous: (-scores[previous], previous))
            if scores[best] != -inf:
                next_scores[state] = scores[best] + log(emission)
                backpointers[t, state] = best
        scores = next_scores
    final_states = [states - 1] if not target else [states - 2, states - 1]
    last = min(final_states, key=lambda state: (-scores[state], state))
    if scores[last] == -inf:
        return impossible
    best_log_probability = float(scores[last])
    frame_states = [last]
    for t in range(steps - 1, 0, -1):
        last = int(backpointers[t, last])
        frame_states.append(last)
    frame_states.reverse()
    spans = [{'target_position': position, 'token_index': token, 'steps': []}
             for position, token in enumerate(target)]
    for t, state in enumerate(frame_states):
        if state % 2:
            spans[state // 2]['steps'].append(t)
    return {'status': 'ok', 'log_probability': best_log_probability,
            'spans': spans, 'frame_states': frame_states,
            'frame_tokens': [state_tokens[state] for state in frame_states]}
