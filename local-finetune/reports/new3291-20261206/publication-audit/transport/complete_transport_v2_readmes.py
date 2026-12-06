"""Small-file completion only; no archive/Parquet rewrites or repeated full hashing."""
from pathlib import Path
import copy,ipaddress,json,re,sys,shutil
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
from public_captcha_archive import sha256
base=Path('/path/to/captcha-assets/new3291-goal-20261206/publish')
source=base/'hf-datasets-transport-v1';target=base/'hf-datasets-transport-v2'
report=Path(__file__).parent
receipt=json.loads((report/'transport-v2-receipt.json').read_text())
shutil.copyfile(report/'transport-v2-receipt.json',report/'transport-v2-receipt.before-readme-url-update.json')
old_url='https://github.com/VanGong1999/tax-invoice-captcha-ocr'
new_url='https://github.com/VanGong1999/captcha-ocr-finetune-toolkit'
zh='当前代码仓库链接以本仓库根目录README为准；完整档案内旧README的链接是保留原字节的历史快照。'
en='The current code repository is the link in this root README; links in archived READMEs remain byte-preserved historical snapshots.'
notes={'README.md':zh+'\n\n'+en,'README.zh-CN.md':zh,'README.en.md':en}
for name,note in notes.items():
    original=(source/name).read_text()
    assert old_url in original and new_url not in original
    revised=original.replace(old_url,new_url)+'\n'+note+'\n'
    (target/name).write_text(revised)
    assert (target/name).read_text()==original.replace(old_url,new_url)+'\n'+note+'\n'
manifest=json.loads((target/'TRANSPORT_MANIFEST.json').read_text())
for item in manifest['files']:
    if item['file'] in notes:item.update(bytes=(target/item['file']).stat().st_size,sha256=sha256(target/item['file']))
(target/'TRANSPORT_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
# Verify only the changed small files; previous independent-copy hashes establish the untouched payloads.
checks=receipt['files'];by_name={x['file']:x for x in checks}
for name in list(notes)+['TRANSPORT_MANIFEST.json']:
    item=by_name[name];item.update(after_sha256=sha256(target/name),after_bytes=(target/name).stat().st_size,changed=True,after_sha256_evidence='fresh small-file hash after URL/manifest patch')
for item in checks:
    name=item['file'];before=source/name;after=target/name
    assert (before.stat().st_dev,before.stat().st_ino)!=(after.stat().st_dev,after.stat().st_ino)
    if name not in {'.gitattributes','TRANSPORT_MANIFEST.json',*notes}:
        assert not item['changed'] and item['before_sha256']==item['after_sha256']
        assert after.stat().st_size==item['before_bytes']
        item['after_sha256_evidence']='verified during independent copy; not rewritten by this small-file patch'
changed=[x['file'] for x in checks if x['changed']]
assert set(changed)=={'.gitattributes','TRANSPORT_MANIFEST.json',*notes}
old_manifest=json.loads((source/'TRANSPORT_MANIFEST.json').read_text())
expected=copy.deepcopy(old_manifest)
for item in expected['files']:
    if item['file'] in {'.gitattributes',*notes}:item.update(bytes=by_name[item['file']]['after_bytes'],sha256=by_name[item['file']]['after_sha256'])
assert manifest==expected
assert sha256(source/'TRANSPORT_MANIFEST.json')==receipt['old_transport_manifest_sha256']
assert sha256(target/'.gitattributes')=='ff876f3ed80cc2833027fbcd431b2d2b433b9f88dbe0c348f5b7abd1619c39b9'
# Do not print matched strings or addresses, even if an unexpected source document fails this check.
ipv4=re.compile(r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])')
ipv6=re.compile(r'(?<![A-Za-z0-9])(?:[0-9A-Fa-f]{0,4}:){2,}[0-9A-Fa-f:.%]*')
counts={'IPv4':0,'IPv6':0,'private_local_path':0,'old_code_url_in_root_docs':0}
for name in notes:
    text=(target/name).read_text()
    counts['private_local_path']+=sum(text.count(v) for v in ['/Users/','/Volumes/','/home/','/mnt/'])
    counts['old_code_url_in_root_docs']+=text.count(old_url)
    for family,pattern in [('IPv4',ipv4),('IPv6',ipv6)]:
        for match in pattern.findall(text):
            try:ipaddress.ip_address(match);counts[family]+=1
            except ValueError:pass
assert all(v==0 for v in counts.values()),'public documentation scanner found forbidden content; values withheld'
receipt.update(transport_bytes=sum((target/x['file']).stat().st_size for x in checks),changed_files=changed,unchanged_files=10,transport_manifest_sha256=sha256(target/'TRANSPORT_MANIFEST.json'),upload_only=['TRANSPORT_MANIFEST.json','README.md','README.zh-CN.md','README.en.md'],current_code_repository=new_url,root_docs_public_content_scan=counts,note='v2.gitattributes exactly matches published remote146bytes. Only rootREADME URLs/authority notes and manifest were patched afterward; original archives and all other payloads remain unchanged. Root uploads four small files, then verifies all15 remotely.')
(report/'transport-v2-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'},ensure_ascii=False,indent=2))
