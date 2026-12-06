"""Run the recorded candidate only after the exact current MPS job terminates."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent

def write(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    plan=json.loads((HERE/'plan.json').read_text());parent=Path(plan['parent_run']);began=time.monotonic()
    write('queue-start.json',dict(pid=os.getpid(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_pid=plan['parent_pid'],plan_sha256=digest(HERE/'plan.json')))
    while True:
        observed=subprocess.run(['ps','-p',str(plan['parent_pid']),'-o','command='],text=True,capture_output=True)
        live=(observed.returncode==0 and 'mps_train.py' in observed.stdout and str(parent) in observed.stdout)
        if not live:break
        if time.monotonic()-began>7200:raise RuntimeError('Exact parent still live after bounded queue wait; do not restart it')
        time.sleep(10)
    assert (parent/'exit-code.txt').read_text().strip()=='0','Previous run did not finish cleanly'
    commands=subprocess.check_output(['ps','-axo','command='],text=True)
    assert not any('mps_train.py' in line and '--device mps' in line for line in commands.splitlines()),'Another MPS training job is active'
    argv=plan['next_argv'];value=lambda flag:argv[argv.index(flag)+1]
    checkpoint=Path(value('--warm-start'));data=Path(value('--data'));run=Path(value('--run'))
    assert not run.exists()
    assert Path('/path/to/external-volume').is_mount()
    assert shutil.disk_usage(run.parent).free>10*1024**3
    assert digest(checkpoint)==plan['source_cpu_checkpoint_sha256']
    assert digest(data/'manifest.json')==plan['data_manifest_sha256']
    assert (checkpoint.parent/'exit-code.txt').read_text().strip()=='0'
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    awake=None
    with (HERE/'training.log').open('xb') as log:
        child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
        write('training-start.json',dict(pid=child.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_exit_code=0,source_checkpoint_sha256=digest(checkpoint),run=str(run)))
        try:
            awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(child.pid)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            code=child.wait()
        finally:
            if awake and awake.poll() is None:
                awake.terminate()
                try:awake.wait(timeout=5)
                except subprocess.TimeoutExpired:awake.kill()
    write('launcher-result.json',dict(exit_code=code,run=str(run),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return code

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        write('launcher-refusal.json',dict(error_type=type(exc).__name__,message=str(exc)))
        raise
