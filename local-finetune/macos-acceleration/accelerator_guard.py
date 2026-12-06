"""Refuse diagnostic GPU work until the protected training run has terminated."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import shlex

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/new3291-20261206'
RUN=Path('/path/to/captcha-assets/new3291-goal-20261206/runs/v5-average-expanded-real-mask-lr1e5-v1')

def is_mps_training_command(command):
    try:arguments=shlex.split(command)
    except ValueError:return 'mps_train.py' in command  # fail closed on malformed ps text
    if not any(Path(arg).name=='mps_train.py' for arg in arguments):return False
    device='mps'  # existing mps_train.py's default
    for i,arg in enumerate(arguments):
        if arg.startswith('--device='):device=arg.split('=',1)[1]
        elif arg=='--device' and i+1<len(arguments):device=arguments[i+1]
    return device.startswith('mps')


def assert_training_finished(pid=None,exit_paths=None):
    if pid is None:
        start=REPORT/'train-start.json'
        pid=json.loads(start.read_text())['pid'] if start.exists() else 22569
    try:os.kill(pid,0)
    except ProcessLookupError:pass
    except PermissionError:raise RuntimeError(f'protected trainer PID {pid} may be live')
    else:raise RuntimeError(f'protected trainer PID {pid} is live; no MPS diagnostics allowed')
    paths=exit_paths if exit_paths is not None else [REPORT/'train-exit.json',RUN/'exit-code.txt']
    terminal=[]
    for p in map(Path,paths):
        if not p.exists():continue
        try:
            if p.suffix=='.json':
                row=json.loads(p.read_text());code=row.get('exit_code',row.get('returncode',row.get('code')))
                if code is None:continue
            else:code=int(p.read_text().strip())
            terminal.append({'path':str(p),'exit_code':int(code)})
        except (ValueError,TypeError):continue
    if not terminal:raise RuntimeError('no valid terminal training record exists; observation timeout is not termination')
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('disable silent MPS CPU fallback for this experiment')
    commands=subprocess.check_output(['ps','-axo','pid=,command='],text=True)
    for line in commands.splitlines():
        parts=line.strip().split(maxsplit=1)
        if len(parts)==2 and is_mps_training_command(parts[1]):
            raise RuntimeError('another live MPS trainer exists; diagnostics require exclusive GPU access')
    return {'protected_pid':pid,'terminal_records':terminal}

@contextlib.contextmanager
def exclusive_diagnostics():
    evidence=assert_training_finished()
    with open(ROOT/'macos-acceleration/.gpu-diagnostics.lock','w') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('another acceleration diagnostic holds the GPU lock')
        evidence=assert_training_finished()  # re-check after acquiring the advisory lock
        yield evidence
