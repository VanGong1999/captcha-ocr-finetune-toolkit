"""Move only this new monitor's NPZ evidence to the authorized external SSD."""
from pathlib import Path
import hashlib
import json
import shutil

OUT=Path(__file__).resolve().parent
DEST=Path('/path/to/captcha-assets/full-data-goal-20261201/eval-cache/tta-singlepixel-control-v1')

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def main():
    assert (OUT/'exit-code.txt').read_text().strip()=='0'
    assert not DEST.exists()
    manifest_path=OUT/'monitor-manifest.json'
    metrics_path=OUT/'metrics.json'
    old_manifest_hash=sha(manifest_path)
    old_metrics_hash=sha(metrics_path)
    shutil.copy2(manifest_path,OUT/'monitor-manifest-inference-original.json')
    shutil.copy2(metrics_path,OUT/'metrics-inference-original.json')
    manifest=json.loads(manifest_path.read_text())
    metrics=json.loads(metrics_path.read_text())
    DEST.mkdir()
    moved=[]
    for entry in manifest['records']:
        for view in ('full','masked'):
            info=entry[view]
            if info is None:
                continue
            for variant in ('baseline','mean'):
                record=info[variant]
                source=OUT/record['path']
                assert sha(source)==record['sha256']
                target=DEST/source.name
                assert not target.exists()
                shutil.copy2(source,target)
                assert sha(target)==record['sha256']
                moved.append(dict(original_path=record['path'],path=str(target),
                                  bytes=target.stat().st_size,sha256=record['sha256']))
                source.unlink()
                record['path']=str(target)
    (OUT/'probabilities').rmdir()
    manifest['probability_evidence_directory']=str(DEST)
    manifest['evidence_relocation']='relocation.json'
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    metrics['manifest_sha256']=sha(manifest_path)
    metrics['probability_evidence_directory']=str(DEST)
    metrics['evidence_relocation']='relocation.json'
    metrics_path.write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
    record=dict(destination=str(DEST),packs=len(moved),bytes=sum(r['bytes'] for r in moved),
        original_manifest_sha256=old_manifest_hash,original_metrics_sha256=old_metrics_hash,
        final_manifest_sha256=sha(manifest_path),final_metrics_sha256=sha(metrics_path),
        script_sha256=sha(__file__),files=moved)
    (OUT/'relocation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='files'}))

if __name__=='__main__':
    main()
