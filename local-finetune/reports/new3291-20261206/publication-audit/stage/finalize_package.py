"""Complete additive reviewed archive metadata and finalize hashes; no network."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
import stage_public_captcha_datasets as s
root=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-v1')
report=Path(__file__).parent
inventory=s.read_json(report.parent/'PRIVATE-current-inventory.json')
store=s.ImageStore(root)
versions=s.read_json(root/'archive/versions.json')
byid={x['id']:x for x in versions}
# Reproject metadata-only material, retain numeric lookup tables and validate the truncated header.
for spec in inventory['datasets']:
    if 'metadata-only' in spec['id']:byid[spec['id']]=s.stage_version(spec,store)
    if spec['id'].startswith('legacy-fpyzm'):byid[spec['id']]=s.stage_legacy_arrays(spec,store)
proposal_root=next(Path(x['source']) for x in inventory['datasets'] if x['id']=='proposal-runs')
for child in sorted(proposal_root.iterdir()):
    if child.is_dir():
        identifier='proposal-runs-'+child.name
        byid[identifier]=s.stage_version(dict(id=identifier,source=str(child),role='model-draft-history-not-human-truth'),store)
versions=list(byid.values())
s.write_json(root/'archive/versions.json',versions)
summary=s.read_json(root/'current-summary.json')
s.write_cards(root,summary,versions)
# Public verification record excludes any source locators.
loader=s.read_json(report/'imagefolder-loader.json')
s.write_json(root/'validation.json',{'imagefolder':loader,'scope':'Offline package verification; no new model inference or online invoice validation','source_labels':'model-assisted human reviewed; historical exposure retained'})
manifest=s.read_json(root/'package-manifest.json')
manifest.update(archive_versions=len(versions),archive_unique_image_blobs=sum(p.is_file() and p.suffix.lower() in s.IMAGE_EXTENSIONS for p in (root/'archive/images').rglob('*')),metadata_only_label_rows=byid['remiai3-chinese-metadata-only-v1']['rows'])
s.write_json(root/'package-manifest.json',manifest)
verified=s.verify_package(root,expected_current={'train':3501,'val':594,'test':655},expected_unreadable=23)
# Verify the union, including unreadable originals, really contains4773 distinct file hashes.
all_current=[]
for split in ['train','val','test']:all_current+=s.read_jsonl(root/'data'/split/'metadata.jsonl')
all_current+=s.read_jsonl(root/'unreadable/metadata.jsonl')
assert len({r['image_sha256'] for r in all_current})==4773
checks=[]
for path in sorted(root.rglob('*')):
    if path.is_file() and path.name not in {'files.json','SHA256SUMS.txt'}:
        checks.append(dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=s.digest(path)))
s.write_json(root/'files.json',checks)
(root/'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in checks))
final=dict(**verified,current=summary,archive_versions=len(versions),metadata_only_label_rows=byid['remiai3-chinese-metadata-only-v1']['rows'],archive_unique_image_blobs=manifest['archive_unique_image_blobs'],all_current_unique_original_hashes=4773,public_file_paths=len(checks)+2,total_public_bytes_without_checksum_lists=sum(r['bytes'] for r in checks),imagefolder_loader_verified=loader['verified'],files_manifest_sha256=s.digest(root/'files.json'),sha256sums_sha256=s.digest(root/'SHA256SUMS.txt'),upload_folder=str(root))
s.write_json(report/'verification.json',final)
print(json.dumps(final,ensure_ascii=False,indent=2))
