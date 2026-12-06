"""V2 same-trajectory-gated CPU checkpoint mean; inference only, not resume."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch


def average_states(first, second, trainable_names):
    if set(first) != set(second) or not set(trainable_names) <= set(first):
        raise ValueError('state keys or trainable parameter names differ')
    output = {}
    for name, a in first.items():
        b = second[name]
        if a.device.type != 'cpu' or b.device.type != 'cpu':
            raise ValueError('only CPU tensors accepted: ' + name)
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('shape/dtype mismatch: ' + name)
        if a.is_floating_point() and (not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise ValueError('nonfinite source tensor: ' + name)
        if name in trainable_names:
            if a.dtype != torch.float32:
                raise ValueError('trainable parameter must be FP32: ' + name)
            value = ((a.to(torch.float64) + b.to(torch.float64)) / 2).to(a.dtype)
            if not torch.isfinite(value).all():
                raise ValueError('nonfinite averaged tensor: ' + name)
            output[name] = value
        else:
            if not torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)):
                raise ValueError('frozen parameter/buffer bytes differ: ' + name)
            output[name] = a.clone()
    return output


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def validate_same_trajectory(payloads, paths, shas):
    """Reject cross-dataset/run inputs before any weight mean or output creation."""
    if len(payloads) != 2 or len(paths) != 2 or len(shas) != 2:
        raise ValueError('exactly two checkpoint identities required')
    if any(not isinstance(p, dict) or p.get('schema') != 2 for p in payloads):
        raise ValueError('same-trajectory averaging requires schema2 checkpoints')
    normalized_paths = [Path(path).resolve() for path in paths]
    if normalized_paths[0] == normalized_paths[1]:
        raise ValueError('source checkpoint paths must be distinct')
    if any(not isinstance(sha, str) or len(sha) != 64 or
           any(c not in '0123456789abcdefABCDEF' for c in sha) for sha in shas):
        raise ValueError('source SHA256 values must be valid hex digests')
    normalized_shas = [sha.lower() for sha in shas]
    if normalized_shas[0] == normalized_shas[1]:
        raise ValueError('source SHA256 values must be distinct')
    identities = [p.get('dataset_identity') for p in payloads]
    required = {'schema', 'actual_records_sha256', 'characters_sha256', 'images_sha256', 'counts'}
    if any(not isinstance(identity, dict) or not required <= set(identity) for identity in identities):
        raise ValueError('complete dataset identity required')
    if identities[0] != identities[1]:
        raise ValueError('dataset identities differ')
    configs = [p.get('config') for p in payloads]
    if any(not isinstance(config, dict) or not config for config in configs):
        raise ValueError('full saved training configuration required')
    if configs[0] != configs[1]:
        raise ValueError('full saved training configurations differ')
    runs = [config.get('run') for config in configs]
    if any(not isinstance(run, str) or not run or not Path(run).is_absolute() for run in runs):
        raise ValueError('absolute saved run path required')
    normalized_runs = [Path(run).resolve() for run in runs]
    if normalized_runs[0] != normalized_runs[1] or any(
            path.parent != run for path, run in zip(normalized_paths, normalized_runs)):
        raise ValueError('saved run does not match both actual source parents')
    epochs = [p.get('epoch') for p in payloads]
    if any(type(epoch) is not int or epoch < 0 for epoch in epochs) or epochs[0] >= epochs[1]:
        raise ValueError('checkpoint epochs must be nonnegative integers in increasing order')
    return dict(dataset_identity_equal=True, dataset_identity_sha256=json_sha(identities[0]),
                training_config_equal=True, training_config_sha256=json_sha(configs[0]),
                run=str(normalized_runs[0]), source_parent_matches_saved_run=True,
                paths=[str(path) for path in normalized_paths], source_paths_distinct=True,
                source_sha256=normalized_shas, source_sha256_distinct=True,
                epochs=epochs, epochs_strictly_increasing=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=Path, required=True)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--scripts', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError('refuse to overwrite output/report')
    torch.set_num_threads(2)
    sys.path.insert(0, str(args.scripts.resolve()))
    from mps_ocr import load_model
    sources, payloads = [], []
    for path in (args.first.resolve(), args.second.resolve()):
        sidecar = Path(str(path) + '.sha256')
        sha = digest(path)
        if sidecar.read_text().split()[0] != sha:
            raise ValueError('source checksum mismatch: ' + str(path))
        sources.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha,
                            checksum_sidecar_sha256=digest(sidecar)))
        payloads.append(torch.load(path, map_location='cpu', weights_only=False))
    first, second = payloads
    if first['schema'] != 2 or second['schema'] != 2 or first['contract'] != second['contract']:
        raise ValueError('checkpoint schema/contracts differ')
    trajectory = validate_same_trajectory(payloads, [args.first, args.second], [s['sha256'] for s in sources])
    model, characters = load_model(args.seed.resolve(), 'cpu')
    cfg = model.config.to_dict(); cfg.pop('_name_or_path', None)
    contract = first['contract']
    if cfg != contract['model_config'] or characters != contract['characters'] or len(characters) != 3634:
        raise ValueError('seed configuration/characters contract mismatch')
    if contract['training']['freeze_bn_statistics'] is not True:
        raise ValueError('frozen BN training contract required')
    model_state = model.state_dict()
    layout = {n: dict(shape=list(t.shape), dtype=str(t.dtype)) for n, t in model_state.items()}
    if layout != contract['state_layout']:
        raise ValueError('checkpoint/seed state layout differs')
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    all_parameters = {n for n, _ in model.named_parameters()}
    frozen_buffers = set(dict(model.named_buffers()))
    if names | (all_parameters - names) | frozen_buffers != set(model_state):
        raise ValueError('unclassified state tensor')
    for payload, source in zip(payloads, sources):
        if set(payload['model']) != set(model_state) or payload['optimizer_parameter_names'] != second['optimizer_parameter_names']:
            raise ValueError('checkpoint state/optimizer parameter identity differs')
        optimizer_names = {n for group in payload['optimizer_parameter_names'] for n in group}
        if optimizer_names != names:
            raise ValueError('optimizer named parameter membership differs from trainable parameters')
        for name, value in payload['model'].items():
            if value.shape != model_state[name].shape or value.dtype != model_state[name].dtype:
                raise ValueError('checkpoint/seed tensor layout differs: '+name)
        source.update(epoch=payload['epoch'], contract_sha256=json_sha(payload['contract']),
                      model_config_sha256=json_sha(payload['contract']['model_config']),
                      characters_sha256=json_sha(payload['contract']['characters']),
                      training_config_sha256=json_sha(payload['config']))
    seed_files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(args.seed.iterdir()) if p.is_file()}
    averaged = average_states(first['model'], second['model'], names)
    details = {}
    for name, value in averaged.items():
        a, b = first['model'][name], second['model'][name]
        # Independent expression verifies each produced FP32 mean before export.
        expected = (0.5 * a.double() + 0.5 * b.double()).float() if name in names else a
        if tensor_sha(value) != tensor_sha(expected):
            raise ValueError('averaging arithmetic/preservation verification failed: '+name)
        details[name] = dict(shape=list(value.shape), dtype=str(value.dtype),
            method='equal_fp64_mean_cast_fp32' if name in names else 'inherited_identical_bytes',
            first_sha256=tensor_sha(a), second_sha256=tensor_sha(b), candidate_sha256=tensor_sha(value))
    model.load_state_dict(averaged, strict=True)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output, safe_serialization=True)
    # Preserve exact source configuration/vocabulary bytes after HF serialization.
    for filename in ('config.json', 'preprocessor_config.json'):
        (args.output/filename).write_bytes((args.seed/filename).read_bytes())
    restored, restored_chars = load_model(args.output, 'cpu')
    restored.eval()
    reloaded_state = restored.state_dict()
    if restored_chars != characters or set(reloaded_state) != set(averaged):
        raise ValueError('HF reload key/vocabulary mismatch')
    for name, value in reloaded_state.items():
        if value.shape != averaged[name].shape or value.dtype != averaged[name].dtype or tensor_sha(value) != tensor_sha(averaged[name]):
            raise ValueError('HF reload tensor mismatch: ' + name)
    with torch.inference_mode():
        probe = torch.zeros((1, 3, 48, 320), dtype=torch.float32, device='cpu')
        original_output = model(probe).last_hidden_state
        reloaded_output = restored(probe).last_hidden_state
    if not torch.isfinite(original_output).all() or tensor_sha(original_output) != tensor_sha(reloaded_output):
        raise ValueError('HF deterministic CPU probe parity failed')
    for path, source in zip((args.first, args.second), sources):
        if digest(path) != source['sha256'] or digest(Path(str(path)+'.sha256')) != source['checksum_sidecar_sha256']:
            raise ValueError('source changed during export')
    for filename, expected in seed_files.items():
        if digest(args.seed/filename) != expected['sha256']:
            raise ValueError('seed file changed during export')
    candidate_files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(args.output.iterdir()) if p.is_file()}
    verification = dict(schema='cpu-checkpoint-average-candidate-v2', same_trajectory=trajectory, verified=True,
        candidate=str(args.output.resolve()), sources=sources, seed=str(args.seed.resolve()), seed_files=seed_files,
        characters=characters, characters_sha256=json_sha(characters), full_source_contract=contract,
        method=dict(weights=[0.5, 0.5], trainable_float_parameters='FP64 sum, divide by 2, cast to original FP32',
                    frozen_buffers='require identical raw bytes, inherit first unchanged',
                    frozen_parameters='require identical raw bytes, inherit first unchanged',
                    bn_recalibrated=False, training_or_evaluation_data_used=False,
                    reference='https://docs.pytorch.org/docs/stable/generated/torch.optim.swa_utils.AveragedModel.html',
                    claim='Checkpoint-averaging control only; no published SWA schedule or accuracy guarantee'),
        device='cpu', torch_version=torch.__version__, state_tensors=len(averaged),
        averaged_trainable_parameters=len(names), inherited_buffers=len(frozen_buffers),
        inherited_frozen_parameters=len(all_parameters-names), all_source_model_tensors_finite=True,
        all_candidate_tensors_finite=True, original_sources_unchanged=True, hf_reload_all_tensors_bitwise_equal=True,
        hf_reload_vocabulary_equal=True, cpu_zero_probe_output_sha256=tensor_sha(original_output),
        hf_reload_cpu_zero_probe_bitwise_equal=True, optimizer_exported=False, resume_artifact=False,
        candidate_files=candidate_files, tensors=details,
        helper_sha256=digest(Path(__file__)))
    # Completion metadata is written only after every source, tensor and HF check passes.
    encoded = (json.dumps(verification, ensure_ascii=False, indent=2)+'\n').encode()
    with args.report.open('xb') as stream: stream.write(encoded)
    with (args.output/'averaging-metadata.json').open('xb') as stream: stream.write(encoded)
    print(json.dumps(dict(verified=True, candidate=str(args.output.resolve()), sources=sources,
        state_tensors=len(averaged), averaged_parameters=len(names), inherited_buffers=len(frozen_buffers),
        hf_reload_all_tensors_bitwise_equal=True, metadata_sha256=digest(args.report)), indent=2), flush=True)


if __name__ == '__main__': main()
