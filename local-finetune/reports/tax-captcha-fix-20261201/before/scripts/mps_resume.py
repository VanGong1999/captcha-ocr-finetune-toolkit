"""Versioned, CPU-portable PyTorch checkpoints. No Paddle imports or GPU work at import."""
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
from pathlib import Path

SCHEMA = 2
TRAINING_FIELDS = ('batch', 'channel_order', 'lr', 'epochs', 'patience', 'seed',
                   'loss', 'freeze_bn_statistics', 'data_kind')


def _json_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def actual_data_identity(data, records, characters):
    """Bind every consumed field and record order, encoded images and decoded pixels."""
    import cv2
    data = Path(data).resolve()
    images = {}
    for rows in records.values():
        for row in rows:
            name = row['image']
            path = (data / name).resolve()
            if not path.is_relative_to(data):
                raise ValueError('image path escapes actual MPS dataset')
            if name not in images:
                pixels = cv2.imread(str(path))
                if pixels is None:
                    raise ValueError('missing/unreadable MPS image: ' + name)
                images[name] = dict(file_sha256=digest(path), shape=list(pixels.shape),
                                    dtype=str(pixels.dtype), pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())
    return dict(schema='mps-records-v2', actual_records_sha256=_json_hash(records),
                characters_sha256=_json_hash(characters), images_sha256=_json_hash(images),
                counts={split: len(rows) for split, rows in records.items()})


def _layout(model):
    return {name: dict(shape=list(value.shape), dtype=str(value.dtype))
            for name, value in model.state_dict().items()}


def training_contract(config, model, characters, sources):
    import cv2
    import torch
    model_config = model.config.to_dict() if hasattr(model, 'config') else {}
    # HF records a machine-local path which does not change the computation.
    model_config.pop('_name_or_path', None)
    versions = {'torch': torch.__version__.split('+')[0], 'opencv_runtime': cv2.__version__}
    for package in ['transformers', 'numpy']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(schema=SCHEMA, training={key: config.get(key, 'reviewed') if key == 'data_kind' else config[key] for key in TRAINING_FIELDS},
                model_class=type(model).__module__ + '.' + type(model).__qualname__,
                model_config=model_config, state_layout=_layout(model), characters=characters,
                sources=sources, versions=versions)


def snapshot_sources(run, paths, project):
    project, run = Path(project).resolve(), Path(run)
    hashes = {}
    for path in paths:
        path = Path(path).resolve()
        relative = path.relative_to(project)
        target = run / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(path.read_bytes())
        hashes[relative.as_posix()] = digest(target)
    (run / 'source-sha256.json').write_text(json.dumps(hashes, indent=2))
    return hashes


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def _family(device):
    return str(device).split(':')[0]


def capture_rng(device):
    import numpy as np
    import torch
    family = _family(device)
    accelerator = None
    if family == 'mps':
        accelerator = torch.mps.get_rng_state().cpu()
    elif family == 'cuda':
        # This trainer owns one model/device. Bind its stream to that device,
        # rather than depending on the number/order of other visible GPUs.
        accelerator = torch.cuda.get_rng_state(device).cpu()
    elif family != 'cpu':
        raise ValueError('unsupported RNG device: ' + str(device))
    return dict(cpu=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                device=family, device_spec=str(device), accelerator=accelerator)


def _validate_rng(state):
    import numpy as np
    import torch
    required = {'cpu', 'numpy', 'python', 'device', 'device_spec', 'accelerator'}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError('checkpoint RNG schema is incomplete; exact resume refused')
    try:
        torch.Generator(device='cpu').set_state(state['cpu'])
        np.random.RandomState(0).set_state(state['numpy'])
        random.Random(0).setstate(state['python'])
        if state['device'] not in {'cpu', 'mps', 'cuda'}:
            raise ValueError('unsupported RNG source device')
        accelerator = state['accelerator']
        if state['device'] != 'cpu' and (not isinstance(accelerator, torch.Tensor)
                or accelerator.dtype != torch.uint8 or accelerator.ndim != 1 or accelerator.numel() == 0):
            raise ValueError('missing/malformed accelerator RNG')
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError('checkpoint RNG state is invalid: ' + str(error)) from error


def restore_rng(state, device, seed):
    import numpy as np
    import torch
    _validate_rng(state)
    family = _family(device)
    migration = state['device_spec'] != str(device)
    if state['device'] == family:
        if family == 'mps':
            if state['accelerator'] is None:
                raise ValueError('checkpoint is missing MPS RNG state')
            torch.mps.set_rng_state(state['accelerator'])
        elif family == 'cuda':
            torch.cuda.set_rng_state(state['accelerator'], device)
    elif family == 'mps':
        torch.mps.manual_seed(seed)
    elif family == 'cuda':
        torch.cuda.manual_seed_all(seed)
    elif family != 'cpu':
        raise ValueError('unsupported RNG device: ' + str(device))
    # Accelerator seeding must not disturb the saved CPU RNG streams.
    torch.set_rng_state(state['cpu'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    return dict(source_device=state['device_spec'], target_device=str(device), device_migration=migration,
                bitwise_equivalence_claim=False,
                note=('Accelerator RNG re-seeded across backends or mapped to the selected device; numerical trajectory may differ.' if migration
                      else 'RNG streams restored; GPU kernel determinism and cross-process equivalence still require measurement.'))


def optimizer_parameter_names(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    try:
        return [[names[id(parameter)] for parameter in group['params']] for group in optimizer.param_groups]
    except KeyError as error:
        raise ValueError('optimizer parameter is not a named model parameter') from error


def write_checksum(path):
    path = Path(path)
    checksum = digest(path)
    with Path(str(path) + '.sha256').open('x') as stream:
        stream.write(checksum + '  ' + path.name + '\n')
    return checksum


def verified_digest(path):
    path = Path(path)
    sidecar = Path(str(path) + '.sha256')
    if not sidecar.is_file():
        raise ValueError('checkpoint SHA256 sidecar missing: ' + str(path))
    fields = sidecar.read_text().strip().split('  ', 1)
    if len(fields) != 2 or fields[1] != path.name or fields[0] != digest(path):
        raise ValueError('checkpoint SHA256 checksum mismatch: ' + str(path))
    return fields[0]


def save_checkpoint(path, model, optimizer, *, epoch, best, best_epoch, stale,
                    identity, contract, device, config, metrics, best_reference):
    import torch
    path = Path(path)
    if path.exists() or Path(str(path) + '.sha256').exists():
        raise FileExistsError('checkpoint revision already exists: ' + str(path))
    reference = (dict(filename=path.name, sha256=None, epoch=epoch, metrics=metrics)
                 if best_epoch == epoch else best_reference)
    if not reference:
        raise ValueError('checkpoint requires a retained best-model reference')
    state = dict(schema=SCHEMA, model=cpu_tree(model.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
                 optimizer_parameter_names=optimizer_parameter_names(model, optimizer),
                 epoch=epoch, best=best, best_epoch=best_epoch, stale=stale,
                 best_artifact=reference, dataset_identity=identity, contract=contract,
                 config=config, rng=capture_rng(device), metrics=metrics)
    temporary = Path(str(path) + '.partial')
    with temporary.open('xb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    # Single-writer experiment directories; final filenames are never reused.
    temporary.rename(path)
    write_checksum(path)


def restore_checkpoint(path, model, optimizer, identity, contract, device):
    import torch
    path = Path(path)
    verified_digest(path)
    state = torch.load(path, map_location='cpu', weights_only=False)
    required = {'schema', 'model', 'optimizer', 'optimizer_parameter_names', 'epoch', 'best',
                'best_epoch', 'stale', 'best_artifact', 'dataset_identity', 'contract', 'config', 'rng', 'metrics'}
    if state.get('schema') != SCHEMA or not required <= state.keys():
        raise ValueError('legacy/incomplete checkpoint schema: exact resume requires v2 actual-record identity, '
                         'training contract, early-stop/best state and CPU/NumPy/Python/device RNG; '
                         'keep the old checkpoint and use a separate explicit warm-start experiment')
    if state['dataset_identity'] != identity:
        raise ValueError('actual MPS records/pixels/characters identity mismatch')
    if state['contract'] != contract:
        changed = [key for key in set(state['contract']) | set(contract)
                   if state['contract'].get(key) != contract.get(key)]
        raise ValueError('exact-resume training/model contract mismatch: ' + ', '.join(sorted(changed)))
    expected = model.state_dict()
    if set(expected) != set(state['model']) or any(
            expected[key].shape != state['model'][key].shape or expected[key].dtype != state['model'][key].dtype
            for key in expected):
        raise ValueError('checkpoint model layout/shape/dtype mismatch')
    if state['optimizer_parameter_names'] != optimizer_parameter_names(model, optimizer):
        raise ValueError('optimizer parameter name/order mismatch')
    _validate_rng(state['rng'])
    if state['epoch'] >= contract['training']['epochs']:
        raise ValueError('checkpoint completed its planned epochs; use a new warm-start stage')
    if state['stale'] >= contract['training']['patience']:
        raise ValueError('checkpoint already reached early stopping; exact resume has no remaining training')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    state['resume_boundary'] = restore_rng(state['rng'], device, contract['training']['seed'])
    return state


def publish_best(run, checkpoint, epoch, metrics):
    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    if checkpoint.parent != run:
        raise ValueError('best checkpoint must live inside the current run')
    checksum = verified_digest(checkpoint)
    reference = dict(filename=checkpoint.name, sha256=checksum, epoch=epoch, metrics=metrics)
    manifest = dict(epoch=epoch, checkpoint=str(checkpoint), checkpoint_sha256=checksum,
                    selection_split='val', metrics=metrics)
    (run / 'best.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return reference


def inherit_best(run, source_checkpoint, state):
    run, source_checkpoint = Path(run), Path(source_checkpoint)
    reference = state['best_artifact']
    if state['best_epoch'] == state['epoch']:
        source = source_checkpoint
    else:
        filename = reference['filename']
        if Path(filename).name != filename:
            raise ValueError('unsafe best checkpoint reference')
        source = source_checkpoint.parent / filename
    checksum = verified_digest(source)
    if reference.get('sha256') and reference['sha256'] != checksum:
        raise ValueError('retained best checkpoint SHA256 mismatch')
    target = run / f'inherited-best-epoch-{state["best_epoch"]:03d}.pt'
    with source.open('rb') as reader, target.open('xb') as writer:
        shutil.copyfileobj(reader, writer)
    if write_checksum(target) != checksum:
        raise ValueError('inherited best checkpoint copy failed checksum')
    return publish_best(run, target, state['best_epoch'], reference['metrics'])
