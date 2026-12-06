"""Sequential, recorded evaluation and next MPS trial; no automatic retry."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def record(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)

def no_other_mps_job():
    commands=subprocess.check_output(['ps','-axo','command='],text=True)
    assert not any('--device mps' in s and ('mps_train.py' in s or 'full_data_evaluate.py cache' in s) for s in commands.splitlines()),'Another MPS job is active'

def main():
    plan=json.loads((HERE/'plan.json').read_text());parent=Path(plan['parent_run'])
    assert (parent/'exit-code.txt').read_text().strip()=='0'
    assert digest(plan['source_checkpoint'])==plan['source_checkpoint_sha256']
    assert digest(Path(plan['data'])/'manifest.json')==plan['data_manifest_sha256']
    assert Path('/path/to/external-volume').is_mount()
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');env.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    record('pipeline-start.json',dict(pid=os.getpid(),awake_pid=awake.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=digest(HERE/'plan.json')))
    try:
        for name in ['cache','decode','train']:
            if name in ['cache','train']:no_other_mps_job()
            if name=='train':
                assert shutil.disk_usage(HERE).free>=plan['minimum_internal_free_gib']*1024**3
                assert digest(plan['source_checkpoint'])==plan['source_checkpoint_sha256']
                assert digest(Path(plan['data'])/'manifest.json')==plan['data_manifest_sha256']
            with (HERE/(name+'.log')).open('xb') as log:
                child=subprocess.Popen(plan[name+'_command'],env=env,stdout=log,stderr=subprocess.STDOUT)
                record(name+'-start.json',dict(pid=child.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                code=child.wait()
            record(name+'-exit.json',dict(exit_code=code,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            if code:return code
        return 0
    finally:
        if awake.poll() is None:
            awake.terminate()
            try:awake.wait(timeout=5)
            except subprocess.TimeoutExpired:awake.kill()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        record('pipeline-refusal.json',dict(error_type=type(exc).__name__,message=str(exc)))
        raise
