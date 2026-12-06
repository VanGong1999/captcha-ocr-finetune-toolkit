"""Offline two-file repair, preserving the already-verified data/archive bytes."""
from pathlib import Path
import copy,json,os,shutil,sys
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
from public_captcha_archive import sha256
try:os.nice(10)
except OSError:pass
base=Path('/path/to/captcha-assets/new3291-goal-20261206/publish')
source=base/'hf-datasets-transport-v1';target=base/'hf-datasets-transport-v2'
remote=Path('/path/to/captcha-assets/new3291-goal-20261206/tools/hf-remote-verification-cache/datasets--gong0907--tax-invoice-captcha-datasets/snapshots/bb51c6e220f94debd073e00391ef1bc36b4fff8f/.gitattributes')
report=Path(__file__).parent
actual=remote.read_bytes()
assert len(actual)==146 and sha256(remote)=='ff876f3ed80cc2833027fbcd431b2d2b433b9f88dbe0c348f5b7abd1619c39b9'
old_manifest_bytes=(source/'TRANSPORT_MANIFEST.json').read_bytes();old_manifest_sha=sha256(source/'TRANSPORT_MANIFEST.json')
old_attrs=(source/'.gitattributes').read_bytes();manifest=json.loads(old_manifest_bytes)
expected={x['file']:x for x in manifest['files']}
assert len(expected)==14 and old_manifest_sha=='ddb6f13547fc779be440456d8cc88d9436a2381af86f710b97117c9baf20f909'
assert not target.exists(),'new independent v2 target must not exist'
target.mkdir()
for name in list(expected)+['TRANSPORT_MANIFEST.json']:shutil.copyfile(source/name,target/name) if (target/name).parent.exists() else ((target/name).parent.mkdir(parents=True),shutil.copyfile(source/name,target/name))
(target/'.gitattributes').write_bytes(actual)
revised=copy.deepcopy(manifest)
for row in revised['files']:
    if row['file']=='.gitattributes':row.update(bytes=146,sha256=sha256(target/'.gitattributes'))
(target/'TRANSPORT_MANIFEST.json').write_text(json.dumps(revised,ensure_ascii=False,indent=2)+'\n')
checks=[]
for name in list(expected)+['TRANSPORT_MANIFEST.json']:
    before=source/name;after=target/name
    assert (before.stat().st_dev,before.stat().st_ino)!=(after.stat().st_dev,after.stat().st_ino),name
    value=sha256(after);old=expected[name]['sha256'] if name in expected else old_manifest_sha
    if name not in {'.gitattributes','TRANSPORT_MANIFEST.json'}:assert value==old,name
    checks.append(dict(file=name,before_sha256=old,after_sha256=value,before_bytes=before.stat().st_size,after_bytes=after.stat().st_size,changed=value!=old,independent_inode=True))
changed=[r['file'] for r in checks if r['changed']]
assert set(changed)=={'.gitattributes','TRANSPORT_MANIFEST.json'}
assert (target/'.gitattributes').read_bytes()==actual
assert json.loads((target/'TRANSPORT_MANIFEST.json').read_text())['archive']==manifest['archive']
assert json.loads((target/'TRANSPORT_MANIFEST.json').read_text())['current']==manifest['current']
assert json.loads((target/'TRANSPORT_MANIFEST.json').read_text())['logical']==manifest['logical']
original_descriptor=next(x for x in manifest['files'] if x['file']=='.gitattributes')
expected_revised=copy.deepcopy(manifest)
next(x for x in expected_revised['files'] if x['file']=='.gitattributes').update(bytes=146,sha256=sha256(remote))
assert revised==expected_revised
assert (source/'TRANSPORT_MANIFEST.json').read_bytes()==old_manifest_bytes and (source/'.gitattributes').read_bytes()==old_attrs
assert {p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()}==set(expected)|{'TRANSPORT_MANIFEST.json'}
receipt=dict(verified=True,network_actions=False,archive_rebuilt=False,parquet_rewritten=False,full_logical_restore_repeated=False,source_preserved=True,independent_copy_of_all15_files=True,transport_directory=str(target),transport_file_count=15,transport_bytes=sum((target/r['file']).stat().st_size for r in checks),published_base_commit='bb51c6e220f94debd073e00391ef1bc36b4fff8f',actual_remote_gitattributes_bytes=146,actual_remote_gitattributes_sha256=sha256(remote),changed_files=changed,unchanged_files=13,files=checks,old_transport_manifest_sha256=old_manifest_sha,transport_manifest_sha256=sha256(target/'TRANSPORT_MANIFEST.json'),upload_only=['TRANSPORT_MANIFEST.json'],note='v2.gitattributes exactly matches already-published remote bytes; root only uploads the revised manifest and then independently verifies all15 remote files')
(report/'transport-v2-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'},ensure_ascii=False,indent=2))
