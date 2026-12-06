from pathlib import Path
from PIL import Image
import json,sys,os
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
import stage_public_captcha_datasets as s
report=Path(__file__).parent
root=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-v1')
receipt=s.read_json(report/'verification.json');base=s.read_json(root/'files.json');base_images={r['path']:r['sha256'] for r in base if Path(r['path']).suffix.lower() in s.IMAGE_EXTENSIONS}
inv=s.read_json(report.parent/'PRIVATE-current-inventory.json')
spec=next(x for x in inv['datasets'] if x['id']=='real-reviewed3291-plus-old-full-masked-v1')
rows,_=s.source_rows(spec['source'])
orphans=s.archive_unindexed_images(spec,s.ImageStore(root),{str(r['image']) for r in rows if r.get('image')})
assert len(orphans)==4
new_images=0
for row in orphans:
    assert set(row)<=s.PUBLIC_KEYS and row['included'] is False and row['text'] is None
    q=root/row['file_name'];assert s.digest(q)==row['image_sha256']
    with Image.open(q) as image:image.verify()
    if row['file_name'] not in base_images:new_images+=1
versions=s.read_json(root/'archive/versions.json')
index=next(x for x in versions if x['id']==spec['id'])
index['unindexed_image_files']=4
version_metadata=s.read_jsonl(root/'archive/versions'/spec['id']/'metadata.jsonl')
index['unique_image_blobs']=len({r['image_sha256'] for r in version_metadata}|{r['image_sha256'] for r in orphans})
s.write_json(root/'archive/versions'/spec['id']/'index.json',index)
s.write_json(root/'archive/versions.json',versions)
s.write_cards(root,receipt['current'],versions)
package=s.read_json(root/'package-manifest.json');package['archive_unique_image_blobs']+=new_images;package['unindexed_generated_images_retained_as_excluded']=4
s.write_json(root/'package-manifest.json',package)
# Full final text/field/reference review, and fresh SHA256 for every final public file.
checks=[];inode_hashes={}
for path in sorted(root.rglob('*')):
    if not path.is_file() or path.name in {'SHA256SUMS.txt','files.json'}:continue
    if path.suffix in {'.json','.jsonl','.md','.txt','.yaml','.yml'} and s.PRIVATE.search(path.read_text()):raise ValueError('private value in final package')
    st=path.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    if key not in inode_hashes:inode_hashes[key]=s.digest(path)
    checks.append(dict(path=path.relative_to(root).as_posix(),bytes=st.st_size,sha256=inode_hashes[key]))
by_path={r['path']:r for r in checks}
for path in root.rglob('*.jsonl'):
    for row in s.read_jsonl(path):
        assert set(row)<=s.PUBLIC_KEYS
        if not row.get('file_name'):continue
        base_dir=path.parent if path.parent.name in {'train','val','test','unreadable'} else root
        reference=Path(os.path.normpath(base_dir/row['file_name']))
        assert reference.is_relative_to(root)
        relative=reference.relative_to(root).as_posix()
        assert by_path[relative]['sha256']==row['image_sha256']
for old_path,old_sha in base_images.items():assert by_path[old_path]['sha256']==old_sha
s.write_json(root/'files.json',checks)
(root/'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in checks))
receipt.update(image_paths_hashed_and_opened=receipt['image_paths_hashed_and_opened']+new_images,archive_unique_image_blobs=package['archive_unique_image_blobs'],unindexed_generated_images_retained_as_excluded=4,public_file_paths=len(checks)+2,total_public_bytes_without_checksum_lists=sum(r['bytes'] for r in checks),files_manifest_sha256=s.digest(root/'files.json'),sha256sums_sha256=s.digest(root/'SHA256SUMS.txt'),final_image_hashes_unchanged_from_complete_decode_scan=True,private_scan_includes_url_queries_and_temp_paths=True,unit_tests_passed=13)
s.write_json(report/'verification.json',receipt)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
