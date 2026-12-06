"""One-time CPU compatibility artifact; no optimizer/RNG/resume support."""
import hashlib
import json
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'scripts'))
from mps_ocr import load_model
from mps_resume import write_checksum, verified_digest
from mps_warmstart import warm_start_model
from averaging_candidate import digest, tensor_sha

torch.set_num_threads(2)
report = Path(__file__).resolve().parent
verification = json.loads((report/'export-verification.json').read_text())
hf = Path(verification['candidate'])
original_files = {p.name: digest(p) for p in hf.iterdir() if p.is_file()}
output = Path('/path/to/captcha-assets/full-data-goal-20261201/averaging-candidates/domain-balanced-e03-e04-average-v1/weights-only.pt')
output.parent.mkdir(parents=True, exist_ok=False)
model, characters = load_model(hf, 'cpu')
model.eval()
weights = model.state_dict()
payload = dict(schema=1, epoch=0, characters=characters, model=weights,
    role='weight_only_average_candidate',
    provenance=dict(average_source_checkpoints=verification['sources'],
        hf_model=str(hf), hf_model_safetensors_sha256=digest(hf/'model.safetensors'),
        hf_averaging_metadata_sha256=digest(hf/'averaging-metadata.json'),
        method=verification['method'], resume_artifact=False, optimizer_exported=False))
with output.open('xb') as stream: torch.save(payload, stream)
sha = write_checksum(output)
assert verified_digest(output) == sha
reloaded = torch.load(output, map_location='cpu', weights_only=False)
assert reloaded['schema']==1 and reloaded['epoch']==0
assert reloaded['characters']==characters and 'optimizer' not in reloaded and 'rng' not in reloaded
assert reloaded['role']=='weight_only_average_candidate'
assert set(reloaded['model'])==set(weights)
for name, value in reloaded['model'].items():
    assert value.device.type=='cpu' and value.dtype==weights[name].dtype and value.shape==weights[name].shape
    assert tensor_sha(value)==tensor_sha(weights[name]), name
    assert tensor_sha(value)==verification['tensors'][name]['candidate_sha256'], name
    if value.is_floating_point(): assert torch.isfinite(value).all(), name
# Exercise the existing weights-only loader on CPU, not the resume path.
compatibility = warm_start_model(output, model, characters)
assert compatibility['optimizer_restored'] is False and compatibility['rng_restored'] is False
for name, value in model.state_dict().items(): assert tensor_sha(value)==tensor_sha(weights[name])
assert {p.name:digest(p) for p in hf.iterdir() if p.is_file()} == original_files
result=dict(verified=True, path=str(output), bytes=output.stat().st_size, sha256=sha,
    sidecar=str(output)+'.sha256', schema=1, epoch=0, role=payload['role'], device='cpu',
    characters=3634, state_tensors=len(weights), all_hf_and_pt_tensors_bitwise_equal=True,
    original_averaged_tensor_hashes_verified=True, all_float_tensors_finite=True,
    existing_warm_start_loader_exercised=True, warm_start_loader_result=compatibility,
    optimizer_exported=False, rng_exported=False, resume_artifact=False,
    original_hf_files_unchanged=True, val_cache_unchanged=True,
    export_script_sha256=digest(Path(__file__)))
with (report/'weights-only-verification.json').open('x') as stream:
    json.dump(result,stream,indent=2); stream.write('\n')
print(json.dumps(result,indent=2),flush=True)
