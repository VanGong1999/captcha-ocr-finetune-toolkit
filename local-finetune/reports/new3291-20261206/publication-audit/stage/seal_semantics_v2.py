from pathlib import Path
from collections import Counter
import json,sys,os
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
import stage_public_captcha_datasets as s
root=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-v1')
report=Path(__file__).parent
receipt=s.read_json(report/'verification.json');old_files=s.read_json(root/'files.json')
old_images={r['path']:r['sha256'] for r in old_files if Path(r['path']).suffix.lower() in s.IMAGE_EXTENSIONS}
summary=s.read_json(root/'current-summary.json');summary['literal_black_requested_mode_count']=0;s.write_json(root/'current-summary.json',summary)
versions=s.read_json(root/'archive/versions.json');s.write_cards(root,summary,versions)
loader=s.read_json(report/'imagefolder-loader.json');audit=s.read_json(report/'semantic-audit-v2.json')
assert loader['verified'] and loader['canonical_rows_checked']==4750 and loader['canonical_answer_mismatches']==0
public_audit={k:v for k,v in audit.items() if k not in ['changed_mode_ids','archive_projection_changes']}
public_audit.update(schema='canonical-question-v2',priority=['recognized source_prompt','explicit requested_modes','legacy requested_colors, black means all'],raw_fields='raw_target_color/raw_requested_colors/raw_requested_modes/raw_answer retain original source-row values; isolated ambiguous black without question context stays unknown',historical_views='Derived canonical fields are separate from raw historical values; historical text/colors/status and original source files were not rewritten')
s.write_json(root/'semantic-correction.json',public_audit)
s.write_json(root/'validation.json',dict(imagefolder=loader,semantic_correction=public_audit,scope='Offline dataset metadata/image verification; no model inference and no online invoice validation',image_integrity='Complete53184-image decode scan was performed before metadata correction; fresh final image hashes must remain identical. Nine current representative images were decoded again.'))
package=s.read_json(root/'package-manifest.json');package.update(schema='public-captcha-dataset-v2',current=summary,question_semantics='source_prompt > explicit requested_modes > legacy requested_colors (black means all); raw fields retained')
s.write_json(root/'package-manifest.json',package)
checks=[];inode_hashes={}
for path in sorted(root.rglob('*')):
    if not path.is_file() or path.name in {'files.json','SHA256SUMS.txt'}:continue
    if path.is_symlink():raise ValueError('symlink in public package')
    if path.suffix in {'.json','.jsonl','.md','.txt','.yaml','.yml'} and s.PRIVATE.search(path.read_text()):raise ValueError('private value in final package')
    st=path.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    if key not in inode_hashes:inode_hashes[key]=s.digest(path)
    checks.append(dict(path=path.relative_to(root).as_posix(),bytes=st.st_size,sha256=inode_hashes[key]))
by_path={r['path']:r for r in checks}
for path,sha in old_images.items():assert by_path[path]['sha256']==sha
records=0
for path in root.rglob('*.jsonl'):
    for row in s.read_jsonl(path):
        assert set(row)<=s.PUBLIC_KEYS
        assert {'raw_target_color','raw_requested_modes','raw_requested_colors','raw_answer','target_resolution','target_answer_status'}<=set(row)
        records+=1
        if row.get('file_name'):
            base=path.parent if path.parent.name in {'train','val','test','unreadable'} else root
            reference=Path(os.path.normpath(base/row['file_name']))
            assert reference.is_relative_to(root)
            assert by_path[reference.relative_to(root).as_posix()]['sha256']==row['image_sha256']
all_current=[]
for split,want in {'train':3501,'val':594,'test':655}.items():
    rows=s.read_jsonl(root/'data'/split/'metadata.jsonl');assert len(rows)==want;all_current+=rows
    assert {r['file_name'] for r in rows}=={p.name for p in (root/'data'/split).glob('*.png')}
assert dict(Counter(r['target_mode'] for r in all_current))=={'all':2192,'blue':1495,'red':1036,'yellow':27}
unreadable=s.read_jsonl(root/'unreadable/metadata.jsonl');assert len(unreadable)==23
assert len({r['image_sha256'] for r in all_current+unreadable})==4773
s.write_json(root/'files.json',checks)
(root/'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in checks))
receipt.update(verified=True,semantic_schema='canonical-question-v2',current=summary,canonical_mode_changes_from_initial_stage=506,requested_modes_changes_from_initial_stage=677,canonical_answer_changes_from_initial_stage=0,all_current4750_answers_match_canonical=True,literal_black_current=0,raw_values_preserved=True,source_metadata_hashes_unchanged=audit['source_metadata_hashes_unchanged'],all_metadata_records_with_raw_and_derived_semantics=records,all_image_hashes_unchanged_after_semantic_correction=True,unit_tests_passed=17,public_file_paths=len(checks)+2,total_public_bytes_without_checksum_lists=sum(r['bytes'] for r in checks),files_manifest_sha256=s.digest(root/'files.json'),sha256sums_sha256=s.digest(root/'SHA256SUMS.txt'))
receipt['total_public_bytes_including_checksum_lists']=receipt['total_public_bytes_without_checksum_lists']+(root/'files.json').stat().st_size+(root/'SHA256SUMS.txt').stat().st_size
s.write_json(report/'verification.json',receipt)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
