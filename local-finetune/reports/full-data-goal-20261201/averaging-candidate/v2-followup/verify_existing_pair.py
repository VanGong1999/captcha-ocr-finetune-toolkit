"""Read-only identity followup; no averaging, export, forward, or cache writes."""
import json
from pathlib import Path
import sys
import torch
from averaging_candidate_v2 import digest, json_sha, validate_same_trajectory

report = Path(__file__).resolve().parent
old_report = report.parent
original = json.loads((old_report/'export-verification.json').read_text())
paths = [Path(source['path']) for source in original['sources']]
shas = [digest(path) for path in paths]
assert shas == [source['sha256'] for source in original['sources']]
assert [path.stat().st_size for path in paths] == [source['bytes'] for source in original['sources']]
payloads = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
result = validate_same_trajectory(payloads, paths, shas)
assert result['epochs'] == [3, 4]
assert payloads[0]['contract'] == payloads[1]['contract']
# JSON metadata stringifies numeric config dictionary keys; bind canonical JSON hashes.
assert json_sha(payloads[0]['contract']) == json_sha(original['full_source_contract'])
assert payloads[0]['config']['resume'] is None and payloads[0]['config']['warm_start'] is None
before = json.loads((report/'preservation-before.json').read_text())
for path, expected in before.items():
    assert Path(path).stat().st_size == expected['bytes'], path
    assert digest(path) == expected['sha256'], path
v1 = old_report/'averaging_candidate.py'
assert digest(v1) == original['helper_sha256']
result.update(verified=True, check='read_only_same_trajectory_identity_followup', device='cpu',
    v2_helper=str(report/'averaging_candidate_v2.py'), v2_helper_sha256=digest(report/'averaging_candidate_v2.py'),
    v1_helper=str(v1), v1_helper_sha256=digest(v1),
    old_export_verification_sha256=digest(old_report/'export-verification.json'),
    full_dataset_identity=payloads[0]['dataset_identity'], full_training_config=payloads[0]['config'],
    current_pair_fixed_epochs=[3,4], old_report_source_binding_verified=True,
    preserved_old_files=len(before), all_preserved_file_hashes_equal=True,
    old_artifacts_or_metadata_modified=False, model_reexported=False,
    averaging_executed=False, forward_executed=False, cache_generated=False,
    train_or_test_data_read=False, optimizer_or_resume_claim=False,
    verification_script_sha256=digest(Path(__file__)))
with (report/'existing-pair-identity-verification.json').open('x') as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2); stream.write('\n')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
