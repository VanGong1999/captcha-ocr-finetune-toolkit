"""Explicit weight-only initialization for a new experiment and fresh optimizer."""
from pathlib import Path
from mps_resume import verified_digest


def warm_start_model(checkpoint, model, characters):
    import torch
    checkpoint = Path(checkpoint).resolve()
    checksum = verified_digest(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    source_characters = (state.get('contract', {}).get('characters')
                         if state.get('schema') == 2 else state.get('characters'))
    if source_characters != characters:
        raise ValueError('warm-start vocabulary/order mismatch')
    weights, expected = state['model'], model.state_dict()
    if set(weights) != set(expected) or any(weights[k].shape != expected[k].shape or
            weights[k].dtype != expected[k].dtype for k in expected):
        raise ValueError('warm-start model layout/shape/dtype mismatch')
    model.load_state_dict(weights, strict=True)
    return dict(parent_checkpoint=str(checkpoint), parent_checkpoint_sha256=checksum,
                parent_epoch=state['epoch'], parent_schema=state.get('schema', 1),
                optimizer_restored=False, rng_restored=False, schedule_restarted=True,
                note='New training stage: weights only; fresh optimizer, seed, schedule and baseline selection.')
