"""Unmodified upstream trainer, with strict weight checks and lossless save history."""
import hashlib
import json
import runpy
import sys
from pathlib import Path
from retention import archive_checkpoint

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/PaddleOCR-src'
sys.path.insert(0, str(SOURCE))
import paddle
import ppocr.utils.save_load as sl
import ppocr.modeling.architectures as architectures
from adaptation import freeze_batchnorm_statistics, restart_schedule
import ppocr.optimizer as optimizer_module
from identity import require_exact_model_state

original_load = sl.load_pretrained_params
original_save = sl.save_model
original_build = architectures.build_model
original_load_model = sl.load_model
original_optimizer = optimizer_module.build_optimizer
schedulers = {}


def tracked_optimizer(*args, **kwargs):
    optimizer, scheduler = original_optimizer(*args, **kwargs)
    schedulers[id(optimizer)] = scheduler
    return optimizer, scheduler


def strict_load_model(config, model, optimizer=None, model_type='det'):
    checkpoint = config['Global'].get('checkpoints')
    if checkpoint:
        params = paddle.load(str(checkpoint) + '.pdparams')
        require_exact_model_state(params, model.state_dict())
        for suffix in ['.pdopt', '.states']:
            if not Path(str(checkpoint) + suffix).is_file():
                raise ValueError('incomplete checkpoint: ' + str(checkpoint))
        print('STRICT_RESUME_CHECK: every model key and shape matched', flush=True)
    restored = original_load_model(config, model, optimizer, model_type)
    if checkpoint and optimizer is not None:
        if config['Global'].get('restart_schedule'):
            restart_schedule(schedulers[id(optimizer)], config['Optimizer']['lr']['learning_rate'])
            print('RESUME: Adam moments restored; explicitly restarted the learning-rate schedule', flush=True)
        elif optimizer.get_lr() <= 0:
            raise ValueError('checkpoint schedule has finished at zero LR; pass --restart-schedule or use --weights for a new stage')
    return restored


def adapted_build(config):
    return freeze_batchnorm_statistics(original_build(config))


def strict_load(model, path):
    path = Path(path)
    if path.suffix != '.pdparams':
        path = Path(str(path) + '.pdparams')
    params = paddle.load(str(path))
    expected = model.state_dict()
    missing = sorted(set(expected) - set(params))
    extra = sorted(set(params) - set(expected))
    mismatch = [k for k in set(expected) & set(params) if list(expected[k].shape) != list(params[k].shape)]
    report = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  expected_keys=len(expected), loaded_keys=len(params), missing=missing, extra=extra,
                  shape_mismatches=mismatch)
    print('STRICT_PRETRAINED_CHECK ' + json.dumps(report), flush=True)
    if missing or extra or mismatch:
        raise ValueError('Pretrained structure/dictionary mismatch; refusing partial initialization')
    return original_load(model, str(path))


def retained_save(model, optimizer, model_path, logger, config, is_best=False, prefix='ppocr', **kwargs):
    result = original_save(model, optimizer, model_path, logger, config, is_best, prefix, **kwargs)
    archived = archive_checkpoint(model_path, prefix)
    logger.info('Preserved checkpoint revision: %s', archived)
    return result


sl.load_pretrained_params = strict_load
sl.load_model = strict_load_model
sl.save_model = retained_save
architectures.build_model = adapted_build
optimizer_module.build_optimizer = tracked_optimizer
runpy.run_path(str(SOURCE / 'tools/train.py'), run_name='__main__')
