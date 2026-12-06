"""Exercise real HF OCR model + Adam + MPS RNG across a v2 checkpoint boundary."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from ctc_tokens import encode_texts
from mps_ocr import load_model, prepare_image, read_records, freeze_bn, synchronize
from mps_resume import (actual_data_identity, training_contract, save_checkpoint,
                        restore_checkpoint, cpu_tree, digest)
from run_registry import register_external_run


def step(model, optimizer, inputs, labels, lengths):
    captured = {}
    hook = model.head.head.register_forward_hook(lambda m, x, y: captured.update(logits=y))
    model.train()
    freeze_bn(model)
    optimizer.zero_grad(set_to_none=True)
    model(inputs)
    logits = captured['logits']
    loss = torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1), labels,
        torch.tensor([logits.shape[1]] * inputs.shape[0]), lengths, blank=0)
    loss.backward()
    norms = {name: float(p.grad.detach().abs().max().cpu()) for name, p in model.named_parameters()
             if p.grad is not None}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    synchronize('mps')
    hook.remove()
    return float(loss.detach().cpu()), norms


def compare_tree(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right), float((left.float() - right.float()).abs().max()) if left.numel() else 0.
    if isinstance(left, dict):
        assert set(left) == set(right)
        checks = [compare_tree(left[k], right[k]) for k in left]
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        checks = [compare_tree(a, b) for a, b in zip(left, right)]
    else:
        return left == right, 0.
    return all(v[0] for v in checks), max((v[1] for v in checks), default=0.)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Silent fallback must be disabled')
    a.run.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    config = dict(batch=4, channel_order='bgr', lr=1e-5, epochs=3, patience=3, seed=20261203,
                  loss='raw logits -> log_softmax -> torch CTCLoss', freeze_bn_statistics=True)
    (a.run/'config.json').write_text(json.dumps(config, indent=2))
    (a.run/'invocation.json').write_text(json.dumps(dict(config_only=False, framework='pytorch', purpose='MPS resume proof')))
    register_external_run(root, a.run)
    try:
        torch.set_num_threads(2)
        torch.manual_seed(config['seed'])
        np.random.seed(config['seed'])
        rows = read_records(a.data, 'reviewed', 'train')[:4]
        arrays = np.stack([prepare_image(cv2.imread(str(a.data/r['image'])))[0] for r in rows])
        inputs = torch.from_numpy(arrays).to('mps')
        model, chars = load_model(a.model, 'mps')
        identity = actual_data_identity(a.data, {'train': rows}, chars)
        sources = {name: digest(root/'scripts'/name) for name in ['mps_resume_probe.py','mps_resume.py','mps_ocr.py']}
        contract = training_contract(config, model, chars, sources)
        encoded, lengths = encode_texts([r['text'] for r in rows], chars)
        labels = torch.tensor(sum(encoded, []), device='mps')
        lengths = torch.tensor(lengths)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
        bn_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                     if 'running_mean' in k or 'running_var' in k or 'num_batches_tracked' in k}
        first_loss, first_norms = step(model, optimizer, inputs, labels, lengths)
        checkpoint = a.run/'step-001.pt'
        save_checkpoint(checkpoint, model, optimizer, epoch=1, best=(0, -1.), best_epoch=1, stale=0,
            identity=identity, contract=contract, device='mps', config=config, metrics={'loss':first_loss}, best_reference=None)
        random_reference = torch.rand(64, device='mps').cpu()
        second_loss, _ = step(model, optimizer, inputs, labels, lengths)
        reference_model, reference_optimizer = cpu_tree(model.state_dict()), cpu_tree(optimizer.state_dict())
        restored, restored_chars = load_model(a.model, 'mps')
        assert restored_chars == chars
        resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=config['lr'])
        state = restore_checkpoint(checkpoint, restored, resumed_optimizer, identity, contract, 'mps')
        random_resumed = torch.rand(64, device='mps').cpu()
        resumed_loss, _ = step(restored, resumed_optimizer, inputs, labels, lengths)
        model_equal, model_delta = compare_tree(reference_model, cpu_tree(restored.state_dict()))
        optimizer_equal, optimizer_delta = compare_tree(reference_optimizer, cpu_tree(resumed_optimizer.state_dict()))
        bn_equal = all(torch.equal(v, restored.state_dict()[k].cpu()) for k, v in bn_before.items())
        rng_equal = torch.equal(random_reference, random_resumed)
        groups = {prefix:sum(v > 0 for k, v in first_norms.items() if k.startswith(prefix))
                  for prefix in sorted({k.split('.')[0]+'.' for k in first_norms})}
        report = dict(device='mps', first_loss=first_loss, uninterrupted_second_loss=second_loss,
            resumed_second_loss=resumed_loss, model_bitwise_equal=model_equal, model_max_abs_delta=model_delta,
            adam_bitwise_equal=optimizer_equal, adam_max_abs_delta=optimizer_delta,
            mps_rng_roundtrip_equal=rng_equal, bn_statistics_unchanged=bn_equal,
            nonzero_gradient_tensors=sum(v > 0 for v in first_norms.values()), gradient_groups=groups,
            source_checkpoint_sha256=digest(checkpoint), data_identity=identity, sources=sources,
            resume_boundary=state['resume_boundary'],
            limitation='Same process, same device and batch. This does not establish cross-process or MPS/CUDA bitwise equivalence.')
        (a.run/'report.json').write_text(json.dumps(report, indent=2))
        assert model_equal and optimizer_equal and rng_equal and bn_equal, report
        (a.run/'exit-code.txt').write_text('0\n')
        print(json.dumps(report, indent=2))
    except BaseException:
        (a.run/'exit-code.txt').write_text('1\n')
        raise
