"""Normalize small model softmax roundoff before strict CTC cache/decoding.

Scaling all classes at a frame by one positive constant preserves every CTC
path's relative score. Grossly invalid/non-probability outputs still fail.
"""
import numpy as np

PROBABILITY_POLICY='float64 row normalization; maximum absolute model softmax sum drift 0.001'


def normalize_model_probabilities(probabilities):
    source=np.asarray(probabilities)
    if source.dtype.kind not in 'fiu' or source.ndim<2 or source.shape[-1]<1:
        raise ValueError('Expected real model probability rows with a class axis')
    p=source.astype(np.float64,copy=True)
    if not np.all(np.isfinite(p)) or np.any(p<0) or np.any(p>1):
        raise ValueError('Model probabilities must be finite and in [0,1]')
    mass=p.sum(axis=-1,keepdims=True)
    if np.any(mass<=0) or np.any(abs(mass-1)>1e-3):
        raise ValueError('Model softmax probability sum drift exceeds 0.001')
    return p/mass
