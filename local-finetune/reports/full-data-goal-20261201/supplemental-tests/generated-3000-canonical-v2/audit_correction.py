"""Independent schema/data integrity audit; canonical truth only, no model evaluation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts'))
from full_data_eval_core import canonical_record

parent, out, report = map(Path, sys.argv[1:4])
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
parent_rows = json.loads((parent/'manifest.json').read_text())
rows = json.loads((out/'manifest.json').read_text())
assert len(parent_rows) == len(rows) == 3000
assert sha(parent/'manifest.json') == '3508100e34c5cf0f73d2bbee4d8f953d532052ff1813798d891eca5eb149ed3d'
parent_policy = json.loads((parent/'design-policy.json').read_text())
correction = json.loads((out/'schema-correction-policy.json').read_text())
provenance = json.loads((out/'provenance.json').read_text())
assert correction['parent_manifest_sha256'] == sha(parent/'manifest.json')
assert correction['parent_design_policy_sha256'] == sha(parent/'design-policy.json')
assert correction['old_builder_snapshot']['sha256'] == parent_policy['source_bindings']['builder']['sha256']
assert sha(correction['old_builder_snapshot']['path']) == correction['old_builder_snapshot']['sha256']
assert sha(correction['new_builder']['path']) == correction['new_builder']['sha256']
assert correction['changed_fields'] == ['requested_modes']
assert correction['seed'] == 20261208 and correction['rendering_performed'] is False
assert provenance['new_samples_added'] == provenance['images_rerendered'] == provenance['inference_runs'] == 0
assert provenance['evaluation_performed'] is False and provenance['asset_registered'] is False
assert provenance['manifest_sha256'] == sha(out/'manifest.json')
assert provenance['parent_manifest_sha256'] == sha(parent/'manifest.json')
assert provenance['schema_correction_policy_sha256'] == sha(out/'schema-correction-policy.json')
assert (out/'parent-provenance.json').read_bytes() == (parent/'provenance.json').read_bytes()
for name in ('design-policy.json', 'design-policy.json.sha256'):
    assert (parent/name).read_bytes() == (out/name).read_bytes()
for directory in (out, report):
    assert (directory/'schema-correction-policy.json').read_bytes() == (out/'schema-correction-policy.json').read_bytes()
    assert (directory/'schema-correction-policy.json.sha256').read_text() == sha(out/'schema-correction-policy.json') + '  schema-correction-policy.json\n'
for key, entry in parent_policy['source_bindings'].items():
    if key != 'builder': assert sha(entry['path']) == entry['sha256']
for entry in provenance['source_bindings'].values(): assert sha(entry['path']) == entry['sha256']
seen, mode_counts, strata = set(), Counter(), Counter()
for old, new in zip(parent_rows, rows):
    assert set(old) == set(new)
    assert {k for k in old if old[k] != new[k]} == {'requested_modes'}
    assert new['requested_modes'] == [old['target_color']]
    assert new['mode'] == old['mode']
    assert new['split'] == 'test' and new['status'] == new['truth_status'] == 'synthesized'
    assert new['data_role'] == 'synthetic_stress_test'
    canonical = canonical_record(new)
    assert canonical['target_mode'] == old['target_color']
    assert canonical['truth_answer'] == new['answer'] == old['answer']
    assert (parent/old['image']).read_bytes() == (out/new['image']).read_bytes()
    with Image.open(out/new['image']) as image:
        assert image.mode == 'RGB' and image.size == (120,50)
        pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
    assert pixel_sha == new['id'] and pixel_sha not in seen
    seen.add(pixel_sha); mode_counts[new['mode']] += 1; strata[new['stratum']] += 1
assert mode_counts == {'ALL':1502,'R':523,'B':478,'Y':497}
assert strata == dict(colored_ascii4=600,colored_chinese3_ascii3=900,black_chinese1_ascii3=750,black_chinese2_ascii2=750)
assert len(list((out/'images').glob('*.png'))) == 3000
result = dict(canonical_record_rows_accepted=3000, canonical_truth_answers_unchanged=3000,
              only_requested_modes_changed=True, image_bytes_and_ids_unchanged=True,
              text_colors_answers_strata_modes_seeds_unchanged=True, unique_pixel_hashes=3000,
              modes=dict(mode_counts), strata=dict(strata), renderer_wrappers_unchanged=True,
              old_builder_snapshot_sha256=correction['old_builder_snapshot']['sha256'],
              new_builder_sha256=correction['new_builder']['sha256'],
              parent_design_policy_preserved=True, parent_manifest_sha256=sha(parent/'manifest.json'),
              manifest_sha256=sha(out/'manifest.json'),
              schema_correction_policy_sha256=sha(out/'schema-correction-policy.json'),
              same_3000_samples_not_additional_samples=True, images_rerendered=0,
              model_inference_runs=0, accuracy_evaluation_performed=False, registered=False)
(report/'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))
