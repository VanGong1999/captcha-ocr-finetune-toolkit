"""Actually restore model+Adam+scheduler, run two finite backward steps and save."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from launch import ROOT, SOURCE, configuration
sys.path.insert(0, str(SOURCE))
import paddle
from infer import load
from adaptation import freeze_batchnorm_statistics, restart_schedule
from ppocr.data import build_dataloader
from ppocr.losses import build_loss
from ppocr.optimizer import build_optimizer
from ppocr.utils.logging import get_logger
from ppocr.utils.save_load import load_model, save_model
from retention import archive_checkpoint


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    config = configuration(ROOT / 'data/synthetic-v1', a.output, epochs=2, batch=4, resume=a.checkpoint)
    logger = get_logger()
    model, _ = load(Path(str(a.checkpoint) + '.pdparams'))
    freeze_batchnorm_statistics(model)
    loader = build_dataloader(config, 'Train', 'cpu', logger, seed=61130)
    optimizer, scheduler = build_optimizer(config['Optimizer'], epochs=2, step_each_epoch=len(loader), model=model)
    restored = load_model(config, model, optimizer)
    # The one-epoch local schedule has reached zero. Preserve model and Adam
    # moments, explicitly start a new LR phase; merely changing T_max leaves zero.
    restart_schedule(scheduler, config['Optimizer']['lr']['learning_rate'])
    if not Path(str(a.checkpoint) + '.pdopt').is_file() or not restored.get('start_epoch'):
        raise ValueError('full checkpoint resume failed')
    criterion = build_loss(config['Loss'])
    key = 'head.ctc_head.fc.weight'
    before = model.state_dict()[key].numpy().copy()
    losses, rates, grad_norms = [], [], []
    for i, batch in enumerate(loader):
        model.train()
        predictions = model(batch[0], data=batch[1:])
        loss = criterion(predictions, batch)['loss']
        if not bool(paddle.isfinite(loss).all()):
            raise ValueError('non-finite resumed loss')
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(bool(paddle.isfinite(g).all()) for g in grads):
            raise ValueError('invalid resumed gradient')
        grad_norms.append(float(paddle.sqrt(sum(paddle.sum(g*g) for g in grads))))
        rates.append(optimizer.get_lr())
        optimizer.step()
        scheduler.step()
        optimizer.clear_grad()
        losses.append(float(loss))
        if i == 1:
            break
    changed = bool((model.state_dict()[key].numpy() != before).any())
    if not changed:
        raise ValueError('weights did not update after restore')
    save_model(model, optimizer, str(a.output), logger, config, prefix='resumed',
               epoch=1, global_step=130, best_model_dict=restored)
    archive_checkpoint(a.output, 'resumed')
    report = dict(checkpoint=str(a.checkpoint), start_epoch=restored['start_epoch'],
                  steps=len(losses), losses=losses, gradient_norms=grad_norms, learning_rates=rates,
                  classifier_weights_changed=changed, optimizer_restored=True,
                  schedule_restarted=True,
                  note='Diagnostic continuation preserving Adam moments with explicitly restarted LR; not a selected deployment model.')
    (a.output / 'resume-report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
