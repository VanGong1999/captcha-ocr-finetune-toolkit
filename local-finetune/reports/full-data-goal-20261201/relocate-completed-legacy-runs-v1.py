"""Verified relocation of terminal legacy runs to the authorized external SSD."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'scripts'))
from run_registry import register_external_run

def files(root):
    result={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Symlink refused')
        if p.is_file():
            with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
            result[str(p.relative_to(root))]=dict(size=p.stat().st_size,sha256=sha)
    return result

def main():
    assert Path('/path/to/external-volume').is_mount()
    out=HERE/'legacy-run-relocation-v1';out.mkdir(exist_ok=False)
    commands=subprocess.check_output(['ps','-axo','command='],text=True)
    for name in ['compatibility-smoke','frozen-bn-warmup']:
        src=PROJECT/'runs'/name
        assert src.is_dir() and not src.is_symlink()
        assert (src/'exit-code.txt').read_text().strip()=='0'
        assert not any(str(src) in command for command in commands.splitlines())
        dst=Path('/path/to/captcha-assets/full-data-goal-20261201/migrated-legacy-runs')/name
        assert not dst.exists()
        before=files(src)
        assert shutil.disk_usage(dst.parent.parent).free>sum(x['size'] for x in before.values())+8*1024**3
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(src,dst)
        assert files(dst)==before
        assert files(src)==before
        receipt=dict(original=str(src),relocated=str(dst),files=before,
            verified_file_count=len(before),bytes=sum(x['size'] for x in before.values()),
            source_terminal_exit_code=0,source_not_running=True,all_bytes_preserved=True,
            verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        # Bind the retained copy into the existing backup resolver before the
        # redundant internal copy is removed. No model/data file is discarded.
        register_external_run(PROJECT,dst)
        receipt_file=out/(name+'.json')
        with receipt_file.open('x') as f:json.dump(receipt,f,indent=2)
        shutil.rmtree(src)
        assert not src.exists()
        assert files(dst)==before
        print(json.dumps(dict(name=name,files=len(before),bytes=receipt['bytes'],destination=str(dst),verified=True)),flush=True)

if __name__=='__main__':main()
