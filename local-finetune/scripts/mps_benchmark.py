"""Measure the same official model and batch on CPU and MPS, with synchronized timing.

This experiment excludes preprocessing, validation, checkpoint IO and compilation warmup.
It is separate from accuracy selection and reads training images only.
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ctc_tokens import encode_texts
from mps_ocr import load_model, prepare_image, freeze_bn, synchronize, read_records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Silent MPS fallback must be disabled')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows = read_records(args.data, 'reviewed', 'train')[:8]
    arrays = np.stack([prepare_image(cv2.imread(str(args.data / row['image'])))[0] for row in rows])
    records = []
    for device in ['cpu', 'mps']:
        for batch in [1, 8]:
            for mode in ['inference', 'training_step']:
                torch.manual_seed(20261201)
                model, characters = load_model(args.model, device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
                values = torch.from_numpy(arrays[:batch]).to(device)
                targets, lengths = encode_texts([row['text'] for row in rows[:batch]], characters)
                labels = torch.tensor(sum(targets, []), dtype=torch.long, device=device)
                target_lengths = torch.tensor(lengths, dtype=torch.long)
                logits = {}
                hook = model.head.head.register_forward_hook(lambda m, x, y: logits.update(value=y))
                if mode == 'training_step':
                    model.train()
                    freeze_bn(model)
                else:
                    model.eval()
                timings = []
                for index in range(3 + args.repeats):
                    synchronize(device)
                    started = time.perf_counter()
                    if mode == 'training_step':
                        optimizer.zero_grad(set_to_none=True)
                        model(values)
                        raw = logits['value']
                        loss = torch.nn.functional.ctc_loss(raw.log_softmax(-1).transpose(0, 1), labels,
                            torch.tensor([raw.shape[1]] * batch), target_lengths, blank=0)
                        if not torch.isfinite(loss).item():
                            raise ValueError('Nonfinite benchmark loss')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                    else:
                        with torch.inference_mode():
                            model(values)
                    synchronize(device)
                    elapsed = time.perf_counter() - started
                    if index >= 3:
                        timings.append(elapsed)
                item = dict(device=device, batch=batch, mode=mode, seconds=timings,
                    median_seconds=statistics.median(timings),
                    images_per_second=batch / statistics.median(timings),
                    total_parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
                records.append(item)
                print(json.dumps(item), flush=True)
                hook.remove()
                del model, optimizer, values, logits, labels
                if mode == 'training_step':
                    del loss, raw
                gc.collect()
                if device == 'mps':
                    torch.mps.empty_cache()
    result = dict(model=str(args.model), model_config_sha256=hashlib.sha256((args.model/'config.json').read_bytes()).hexdigest(),
        torch=torch.__version__, platform=platform.platform(), threads=2, warmup=3, repeats=args.repeats,
        data_ids=[row['id'] for row in rows], split='train', records=records,
        scope='Forward or complete optimizer step on identical BGR batches; excludes IO/validation/preprocessing; FP32; BN statistics frozen.')
    (args.output/'benchmark.json').write_text(json.dumps(result, indent=2))
