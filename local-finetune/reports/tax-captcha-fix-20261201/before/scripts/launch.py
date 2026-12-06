"""Generate a relocatable experiment and invoke official PaddleOCR training."""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import yaml
from identity import dataset_identity, require_same_identity
from run_registry import register_external_run

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/PaddleOCR-src'


def create_run_directory(run_root, name):
    run_root = Path(run_root).resolve()
    output = (run_root / name).resolve()
    if output == run_root or not output.is_relative_to(run_root):
        raise ValueError('run name must stay inside the selected run root')
    output.mkdir(parents=True, exist_ok=False)
    return output


def configuration(data, output, device='cpu', epochs=3, batch=4, resume=None, weights=None):
    config = yaml.safe_load((SOURCE / 'configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml').read_text())
    dictionary = SOURCE / 'ppocr/utils/dict/ppocrv5_dict.txt'
    for split in ['train', 'val']:
        listing = data / f'{split}.txt'
        if not listing.is_file() or not listing.read_text().strip():
            raise ValueError(f'{split} labels are empty: {listing}; review/export labels first')
        for line in listing.read_text().splitlines():
            name, text = line.split('\t')
            path = (data / name).resolve()
            if not path.is_relative_to(data.resolve()) or not path.is_file():
                raise ValueError(f'unsafe or missing image: {name}')
            vocabulary = set(dictionary.read_text().splitlines()) | {' '}
            if not text or len(text) > 25 or set(text) - vocabulary:
                raise ValueError(f'invalid/OOV label: {text}')
    g = config['Global']
    g.update(use_gpu=device == 'gpu', distributed=False, epoch_num=epochs,
             save_model_dir=str(output), save_epoch_step=1, eval_batch_step=[0, 32],
             print_batch_step=4, log_smooth_window=4, cal_metric_during_train=True,
             character_dict_path=str(dictionary),
             pretrained_model=str(weights or ROOT / 'models/PP-OCRv5_mobile_rec_pretrained.pdparams'),
             checkpoints=str(resume) if resume else None, use_visualdl=False, seed=61130,
             use_amp=False, freeze_batchnorm_statistics=True, save_res_path=str(output / 'predictions.txt'))
    config['Optimizer']['lr'].update(learning_rate=1e-5, warmup_epoch=0)
    for mode, split in [('Train', 'train'), ('Eval', 'val')]:
        section = config[mode]
        section.pop('sampler', None)
        section['dataset'] = dict(name='SimpleDataSet', data_dir=str(data),
            label_file_list=[str(data / f'{split}.txt')], transforms=[
                {'DecodeImage': {'img_mode': 'BGR', 'channel_first': False}},
                {'MultiLabelEncode': {'gtc_encode': 'NRTRLabelEncode'}},
                {'RecResizeImg': {'image_shape': [3, 48, 320]}},
                {'KeepKeys': {'keep_keys': ['image', 'label_ctc', 'label_gtc', 'length', 'valid_ratio']}}])
        section['loader'].update(batch_size_per_card=batch, num_workers=0 if device == 'cpu' else 2,
                                 drop_last=False, shuffle=mode == 'Train', use_shared_memory=False)
    return config


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT / 'data/synthetic-v1')
    p.add_argument('--run', default='synthetic-warmup')
    p.add_argument('--run-root', type=Path, default=ROOT / 'runs', help='checkpoint root, including an external SSD')
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--resume', type=Path)
    p.add_argument('--weights', type=Path, help='warm start weights, with a fresh optimizer for a new data stage')
    p.add_argument('--restart-schedule', action='store_true', help='explicitly restart LR while retaining restored Adam moments')
    p.add_argument('--gpus', help='e.g. 0 or 0,1,2,3; GPU mode only')
    p.add_argument('--config-only', action='store_true')
    a = p.parse_args()
    if a.gpus and a.device != 'gpu':
        p.error('--gpus requires --device gpu')
    if a.resume and a.weights:
        p.error('choose either --resume or --weights')
    if a.restart_schedule and not a.resume:
        p.error('--restart-schedule requires --resume')
    if a.resume and any(not Path(str(a.resume) + suffix).is_file() for suffix in ['.pdparams', '.pdopt', '.states']):
        p.error('resume requires the complete .pdparams/.pdopt/.states checkpoint prefix')
    # Prevent accidental output directory reuse, preserving every experiment.
    if a.learning_rate <= 0:
        p.error('--learning-rate must be positive')
    if str(a.run_root).startswith('/path/to/external-volume/') and not Path('/path/to/external-volume').is_mount():
        p.error('TECLAST is not mounted')
    output = create_run_directory(a.run_root, a.run)
    config = configuration(a.data.resolve(), output, a.device, a.epochs, a.batch,
                           a.resume.resolve() if a.resume else None, a.weights.resolve() if a.weights else None)
    config['Global']['restart_schedule'] = a.restart_schedule
    config['Optimizer']['lr']['learning_rate'] = a.learning_rate
    identity = dataset_identity(a.data, SOURCE / 'ppocr/utils/dict/ppocrv5_dict.txt')
    if a.resume:
        previous = next((p / 'dataset-identity.json' for p in a.resume.resolve().parents
                         if (p / 'dataset-identity.json').is_file()), None)
        if previous is None:
            p.error('resume requires dataset-identity.json beside the original run')
        require_same_identity(json.loads(previous.read_text()), identity)
        import pickle
        states = pickle.loads(Path(str(a.resume) + '.states').read_bytes())
        if a.epochs <= states.get('epoch', 0):
            p.error('--epochs must exceed the checkpoint completed epoch count')
    (output / 'dataset-identity.json').write_text(json.dumps(identity, indent=2))
    multi = bool(a.gpus and ',' in a.gpus)
    config['Global']['distributed'] = multi
    (output / 'config.yml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    command = [sys.executable]
    if multi:
        command += ['-m', 'paddle.distributed.launch', '--gpus', a.gpus,
                    '--log_dir', str(output / 'distributed-logs')]
    command += [str(ROOT / 'scripts/train_bootstrap.py'), '-c', str(output / 'config.yml')]
    env = dict(os.environ, PYTHONPATH=str(SOURCE), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               FLAGS_cpu_num_threads='4', PYTHONUNBUFFERED='1')
    if a.gpus and not multi:
        env['CUDA_VISIBLE_DEVICES'] = a.gpus
    (output / 'invocation.json').write_text(json.dumps(dict(command=command,
        python=sys.version, platform=platform.platform(), device=a.device,
        data=str(a.data.resolve()), resume=str(a.resume), config_only=a.config_only,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2))
    register_external_run(ROOT,output)
    if a.config_only:
        print(output / 'config.yml')
        sys.exit(0)
    with (output / 'console.log').open('w') as log:
        process = subprocess.Popen(command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            code = process.wait()
    (output / 'exit-code.txt').write_text(str(code) + '\n')
    print(f'Training exit={code}; evidence: {output}', flush=True)
    sys.exit(code)
