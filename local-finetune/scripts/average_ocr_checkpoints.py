"""CPU same-trajectory equal checkpoint means; inference artifacts, never resume.

All source/run/seed hashes are verified before and after export. Only FP32
trainable parameters are averaged using FP64; frozen parameters and buffers must
be byte-identical. Vocabulary size comes from the actual model contract.
"""
import argparse
import datetime
import importlib.metadata
import hashlib
import json
from pathlib import Path
import sys
import torch

def average_states(first, second, trainable_names):
    if set(first) != set(second) or not set(trainable_names) <= set(first):
        raise ValueError('state keys or trainable parameter names differ')
    trainable_names = set(trainable_names)
    output = {}
    for name, a in first.items():
        b = second[name]
        if a.device.type != 'cpu' or b.device.type != 'cpu':
            raise ValueError('only CPU tensors accepted: ' + name)
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('shape/dtype mismatch: ' + name)
        if (a.is_floating_point() or a.is_complex()) and (not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise ValueError('nonfinite source tensor: ' + name)
        if name in trainable_names:
            if a.dtype != torch.float32:
                raise ValueError('trainable parameter must be FP32: ' + name)
            value = ((a.detach().to(torch.float64) + b.detach().to(torch.float64)) / 2).to(a.dtype)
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
    if value.device.type != 'cpu':
        raise ValueError('tensor hash accepts CPU tensors only')
    return hashlib.sha256(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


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
    contracts = [p.get('contract') for p in payloads]
    if any(not isinstance(contract, dict) or contract.get('schema') != 2 for contract in contracts) or contracts[0] != contracts[1]:
        raise ValueError('complete schema2 checkpoint contracts must match')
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
    return dict(contracts_equal=True, contract_sha256=json_sha(contracts[0]), dataset_identity_equal=True, dataset_identity_sha256=json_sha(identities[0]),
                training_config_equal=True, training_config_sha256=json_sha(configs[0]),
                run=str(normalized_runs[0]), source_parent_matches_saved_run=True,
                paths=[str(path) for path in normalized_paths], source_paths_distinct=True,
                source_sha256=normalized_shas, source_sha256_distinct=True,
                epochs=epochs, epochs_strictly_increasing=True)



def safe_relative_file(root,relative):
    root=Path(root).resolve();relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe source path')
    path=root
    for part in relative.parts:
        path=path/part
        if path.is_symlink():raise ValueError('symlink in source path')
    if not path.is_file() or not path.resolve().is_relative_to(root):raise ValueError('missing/escaping source file')
    return path


def validate_run_artifacts(run,payload,project_root):
    """Verify saved run JSON and actual source snapshots, without reading data."""
    run=Path(run).resolve();project_root=Path(project_root).resolve();files={}
    for filename,key in [('config.json','config'),('dataset-identity.json','dataset_identity'),('training-contract.json','contract')]:
        path=safe_relative_file(run,filename)
        # Disk JSON cannot retain Python tuple/int-key representation. Compare its
        # exact JSON round-trip semantics; checkpoint-vs-checkpoint stays strict.
        if json.loads(path.read_text())!=json.loads(json.dumps(payload[key],ensure_ascii=False)):
            raise ValueError('run artifact differs from checkpoint: '+filename)
        files[str(path)]=digest(path)
    source_manifest=safe_relative_file(run,'source-sha256.json')
    sources=json.loads(source_manifest.read_text())
    if not isinstance(sources,dict) or not sources or sources!=payload['contract'].get('sources'):
        raise ValueError('source manifest differs from checkpoint contract')
    files[str(source_manifest)]=digest(source_manifest)
    snapshots={};current={}
    for relative,expected in sources.items():
        if not isinstance(expected,str) or len(expected)!=64:raise ValueError('invalid source checksum')
        snapshot=safe_relative_file(run/'source',relative);present=safe_relative_file(project_root,relative)
        if digest(snapshot)!=expected:raise ValueError('snapshot source checksum mismatch: '+relative)
        if digest(present)!=expected:raise ValueError('current source checksum mismatch: '+relative)
        snapshots[relative]=expected;current[relative]=expected
        files[str(snapshot)]=expected;files[str(present)]=expected
    return dict(snapshot_sources_verified=True,current_sources_verified=True,snapshot_sources=snapshots,
                current_sources=current,verified_file_sha256=files)


def validate_seed_contract(model,characters,contract):
    cfg=model.config.to_dict();cfg.pop('_name_or_path',None)
    if contract.get('schema')!=2 or cfg!=contract.get('model_config') or characters!=contract.get('characters'):
        raise ValueError('seed configuration/characters contract mismatch')
    if not characters or cfg.get('head_out_channels')!=len(characters):
        raise ValueError('actual head/vocabulary length differs')
    if contract.get('training',{}).get('freeze_bn_statistics') is not True:
        raise ValueError('frozen BN training contract required')
    actual_class=type(model).__module__+'.'+type(model).__qualname__
    if contract.get('model_class',actual_class)!=actual_class:raise ValueError('seed model class differs')
    state=model.state_dict()
    layout={name:dict(shape=list(value.shape),dtype=str(value.dtype)) for name,value in state.items()}
    if layout!=contract.get('state_layout'):raise ValueError('seed state layout differs from contract')
    if any(value.device.type!='cpu' for value in state.values()):raise ValueError('seed must be on CPU')
    trainable={name for name,parameter in model.named_parameters() if parameter.requires_grad}
    parameters=set(dict(model.named_parameters()));buffers=set(dict(model.named_buffers()))
    if parameters|buffers!=set(state) or parameters&buffers:raise ValueError('unclassified state tensor')
    return dict(characters=len(characters),trainable_names=trainable,all_parameter_names=parameters,buffer_names=buffers)


def reject_training_state(value):
    if isinstance(value,dict):
        if any(key in {'optimizer','optimizer_state_dict','rng','random_state','scaler'} for key in value):
            raise ValueError('training state is forbidden in weights-only artifact')
        for child in value.values():reject_training_state(child)
    elif isinstance(value,(list,tuple)):
        for child in value:reject_training_state(child)


def export_weights_only(path,weights,characters,provenance):
    """Schema1 compatibility output; no optimizer/RNG, never a resume artifact."""
    from mps_resume import write_checksum,verified_digest
    path=Path(path)
    if path.exists() or Path(str(path)+'.sha256').exists():raise FileExistsError('weights-only output exists')
    reject_training_state(provenance)
    if not isinstance(weights,dict) or not weights:raise ValueError('nonempty model state required')
    for name,value in weights.items():
        if not isinstance(value,torch.Tensor) or value.device.type!='cpu':raise ValueError('CPU tensor required: '+name)
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError('nonfinite weight tensor: '+name)
    payload=dict(schema=1,epoch=0,characters=list(characters),model={name:value.detach().clone() for name,value in weights.items()},
                 role='weight_only_average_candidate',provenance=provenance)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:torch.save(payload,stream)
    checksum=write_checksum(path)
    if verified_digest(path)!=checksum:raise ValueError('weights-only sidecar failed')
    restored=torch.load(path,map_location='cpu',weights_only=True)
    if set(restored)!=set(payload) or restored['schema']!=1 or restored['epoch']!=0 or restored['characters']!=characters:
        raise ValueError('weights-only schema/vocabulary reload mismatch')
    if restored['role']!=payload['role'] or restored['provenance']!=provenance:raise ValueError('weights-only provenance differs')
    if set(restored['model'])!=set(weights):raise ValueError('weights-only keys differ')
    for name,value in restored['model'].items():
        if value.shape!=weights[name].shape or value.dtype!=weights[name].dtype or tensor_sha(value)!=tensor_sha(weights[name]):
            raise ValueError('weights-only tensor byteproof failed: '+name)
    return dict(path=str(path.resolve()),bytes=path.stat().st_size,sha256=checksum,sidecar=str(path.resolve())+'.sha256',
                schema=1,epoch=0,role=payload['role'],characters=len(characters),state_tensors=len(weights),
                reloaded_all_tensor_bytes_equal=True,optimizer_exported=False,rng_exported=False,resume_artifact=False)


def runtime_versions():
    import cv2
    return dict(torch=torch.__version__.split('+')[0],opencv_runtime=cv2.__version__,
                transformers=importlib.metadata.version('transformers'),numpy=importlib.metadata.version('numpy'))


def build_candidate(seed,first_path,second_path,output,artifact_directory):
    from mps_ocr import load_model
    from mps_resume import verified_digest
    from mps_warmstart import warm_start_model
    torch.set_num_threads(2)
    seed=Path(seed).resolve();output=Path(output).resolve();artifact_directory=Path(artifact_directory).resolve()
    paths=[Path(first_path).resolve(),Path(second_path).resolve()]
    if output.exists() or artifact_directory.exists():raise FileExistsError('refuse to overwrite candidate/artifact directory')
    if output==artifact_directory or output.is_relative_to(artifact_directory) or artifact_directory.is_relative_to(output):
        raise ValueError('HF output and artifact directory must be separate')
    sources=[];payloads=[]
    for path in paths:
        sha=verified_digest(path);sidecar=Path(str(path)+'.sha256')
        sources.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha,checksum_sidecar_sha256=digest(sidecar)))
        payloads.append(torch.load(path,map_location='cpu',weights_only=False))
    trajectory=validate_same_trajectory(payloads,paths,[source['sha256'] for source in sources])
    first,second=payloads;contract=first['contract'];run=paths[0].parent
    source_evidence=validate_run_artifacts(run,first,Path(__file__).resolve().parents[1])
    if Path(first['config']['model']).resolve()!=seed:raise ValueError('seed path differs from saved training configuration')
    if runtime_versions()!=contract.get('versions'):raise ValueError('installed runtime versions differ from training contract')
    model,characters=load_model(seed,'cpu');classification=validate_seed_contract(model,characters,contract)
    if first['dataset_identity']['characters_sha256']!=json_sha(characters):raise ValueError('dataset vocabulary identity differs')
    state=model.state_dict();trainable=classification['trainable_names'];parameters=classification['all_parameter_names'];buffers=classification['buffer_names']
    for payload,source in zip(payloads,sources):
        if set(payload.get('model',{}))!=set(state):raise ValueError('checkpoint/seed state keys differ')
        optimizer_names=payload.get('optimizer_parameter_names')
        if optimizer_names!=second.get('optimizer_parameter_names') or not isinstance(optimizer_names,list):
            raise ValueError('optimizer parameter identity/order differs')
        flattened=[name for group in optimizer_names for name in group]
        if len(flattened)!=len(set(flattened)) or set(flattened)!=trainable:
            raise ValueError('optimizer named membership differs from trainable parameters')
        for name,value in payload['model'].items():
            if value.shape!=state[name].shape or value.dtype!=state[name].dtype or value.device.type!='cpu':
                raise ValueError('checkpoint/seed tensor layout differs: '+name)
            if name not in trainable and tensor_sha(value)!=tensor_sha(state[name]):
                raise ValueError('frozen source/seed tensor bytes differ: '+name)
        source.update(epoch=payload['epoch'],contract_sha256=json_sha(payload['contract']),
                      training_config_sha256=json_sha(payload['config']),characters_sha256=json_sha(characters))
    seed_files={path.name:dict(bytes=path.stat().st_size,sha256=digest(path)) for path in sorted(seed.iterdir()) if path.is_file()}
    averaged=average_states(first['model'],second['model'],trainable);details={}
    for name,value in averaged.items():
        a,b=first['model'][name],second['model'][name]
        expected=(.5*a.double()+.5*b.double()).float() if name in trainable else a
        if tensor_sha(value)!=tensor_sha(expected):raise ValueError('independent mean/preservation byteproof failed: '+name)
        details[name]=dict(shape=list(value.shape),dtype=str(value.dtype),
                           method='equal_fp64_mean_cast_fp32' if name in trainable else 'inherited_identical_bytes',
                           first_sha256=tensor_sha(a),second_sha256=tensor_sha(b),candidate_sha256=tensor_sha(value))
    loaded=model.load_state_dict(averaged,strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:raise ValueError('strict candidate state reload failed')
    model.eval();output.mkdir(parents=True,exist_ok=False);artifact_directory.mkdir(parents=True,exist_ok=False)
    (artifact_directory/'BUILD_STARTED.json').write_text(json.dumps({'role':'inference_only_average_candidate','sources':sources,'output':str(output)},indent=2))
    model.save_pretrained(output,safe_serialization=True)
    for filename in ['config.json','preprocessor_config.json']:(output/filename).write_bytes((seed/filename).read_bytes())
    restored,restored_characters=load_model(output,'cpu');restored.eval();reloaded_state=restored.state_dict()
    if restored_characters!=characters or set(reloaded_state)!=set(averaged):raise ValueError('HF reload key/vocabulary mismatch')
    for name,value in reloaded_state.items():
        if value.shape!=averaged[name].shape or value.dtype!=averaged[name].dtype or tensor_sha(value)!=details[name]['candidate_sha256']:
            raise ValueError('HF strict reload tensor byteproof failed: '+name)
    with torch.inference_mode():
        zero=torch.zeros((1,3,48,320),dtype=torch.float32,device='cpu')
        before_output=model(zero).last_hidden_state;after_output=restored(zero).last_hidden_state
    if before_output.shape[-1]!=len(characters) or not torch.isfinite(before_output).all() or tensor_sha(before_output)!=tensor_sha(after_output):
        raise ValueError('HF CPU zero-probe byteproof failed')
    method=dict(weights=[.5,.5],trainable_float_parameters='FP64 sum / 2, cast to FP32',frozen_buffers='require identical bytes including seed; inherit unchanged',
                frozen_parameters='require identical bytes including seed; inherit unchanged',bn_recalibrated=False,
                training_or_evaluation_data_used=False,claim='Checkpoint-averaging candidate only; accuracy is unmeasured and this is not a resume artifact')
    base_proof=dict(schema='cpu-ocr-checkpoint-average-v1',verified=True,same_trajectory=trajectory,source_audit=source_evidence,
                    candidate=str(output),sources=sources,seed=str(seed),seed_files=seed_files,full_source_contract=contract,
                    characters=len(characters),characters_sha256=json_sha(characters),method=method,device='cpu',torch_version=torch.__version__,
                    state_tensors=len(averaged),averaged_trainable_parameters=len(trainable),inherited_buffers=len(buffers),
                    inherited_frozen_parameters=len(parameters-trainable),all_candidate_and_source_tensors_finite=True,
                    hf_strict_reload_all_tensor_bytes_equal=True,hf_reload_vocabulary_equal=True,
                    cpu_zero_probe_shape=list(before_output.shape),cpu_zero_probe_sha256=tensor_sha(before_output),hf_zero_probe_bytes_equal=True,
                    optimizer_exported=False,rng_exported=False,resume_artifact=False,helper_sha256=digest(Path(__file__)),tensors=details)
    metadata=output/'averaging-metadata.json'
    with metadata.open('x') as stream:json.dump(base_proof,stream,ensure_ascii=False,indent=2);stream.write('\n')
    hf_files_before={path.name:digest(path) for path in output.iterdir() if path.is_file()}
    provenance=dict(source_checkpoints=sources,seed=str(seed),hf_model=str(output),hf_model_safetensors_sha256=digest(output/'model.safetensors'),
                    hf_averaging_metadata_sha256=digest(metadata),method=method,inference_only=True,resume_artifact=False)
    weights_proof=export_weights_only(artifact_directory/'weights-only.pt',reloaded_state,characters,provenance)
    compatibility=warm_start_model(Path(weights_proof['path']),restored,characters)
    if compatibility['optimizer_restored'] or compatibility['rng_restored']:raise ValueError('weights-only loader restored training state')
    for name,value in restored.state_dict().items():
        if tensor_sha(value)!=details[name]['candidate_sha256']:raise ValueError('existing weights-only loader tensor mismatch: '+name)
    for path,source in zip(paths,sources):
        if verified_digest(path)!=source['sha256'] or digest(Path(str(path)+'.sha256'))!=source['checksum_sidecar_sha256']:
            raise ValueError('original checkpoint/sidecar changed during build')
    for filename,evidence in seed_files.items():
        if digest(seed/filename)!=evidence['sha256']:raise ValueError('seed file changed during build')
    if validate_run_artifacts(run,first,Path(__file__).resolve().parents[1])!=source_evidence:
        raise ValueError('run/source artifact changed during build')
    if {path.name:digest(path) for path in output.iterdir() if path.is_file()}!=hf_files_before:
        raise ValueError('HF candidate changed during weights-only export')
    complete=dict(base_proof,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),weights_only=weights_proof,
                  existing_weights_only_loader=compatibility,all_hf_and_pt_tensors_bitwise_equal=True,
                  original_checkpoint_seed_run_sources_unchanged=True,hf_files=hf_files_before,
                  verification_scope='No TRAIN/VAL/TEST or other dataset inference. CPU zero tensor only.')
    report=artifact_directory/'verification.json'
    with report.open('x') as stream:json.dump(complete,stream,ensure_ascii=False,indent=2);stream.write('\n')
    with (artifact_directory/'COMPLETE.json').open('x') as stream:
        json.dump(dict(verified=True,verification_sha256=digest(report),hf_model_safetensors_sha256=digest(output/'model.safetensors'),
                       weights_only_sha256=weights_proof['sha256'],resume_artifact=False),stream,indent=2);stream.write('\n')
    return complete


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ['seed','first','second','output','artifact-directory']:parser.add_argument('--'+option,type=Path,required=True)
    args=parser.parse_args()
    result=build_candidate(args.seed,args.first,args.second,args.output,args.artifact_directory)
    print(json.dumps(dict(verified=True,candidate=result['candidate'],characters=result['characters'],state_tensors=result['state_tensors'],
                          model_safetensors_sha256=result['hf_files']['model.safetensors'],weights_only=result['weights_only'],
                          hf_strict_reload_all_tensor_bytes_equal=True,cpu_zero_probe_sha256=result['cpu_zero_probe_sha256'],resume_artifact=False),indent=2),flush=True)

if __name__=='__main__':main()
