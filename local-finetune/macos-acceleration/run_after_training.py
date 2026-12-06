"""Run exclusive MPS numeric tests and benchmarks after explicit trainer exit.

Default is a one-shot guard. --wait polls every 10 seconds without terminating
or restarting training. Failure terminal records stop this runner for diagnosis.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from accelerator_guard import assert_training_finished,exclusive_diagnostics,ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--repeats',type=int,default=9)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--image-list',type=Path)
    parser.add_argument('--background-note',default='Not surveyed; diagnostic GPU access is serialized, not an absolute-idle-machine claim')
    parser.add_argument('--numerics-only',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'reports/new3291-20261206/macos-acceleration')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    status=args.output_dir/'gpu-experiment-state.json'
    def record(state,**fields):
        row={'state':state,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**fields}
        status.write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
    previous=None
    while True:
        try:evidence=assert_training_finished();break
        except RuntimeError as error:
            if str(error)!=previous:record('waiting_for_protected_training',reason=str(error));previous=str(error)
            if not args.wait:return 75
            time.sleep(10)
    if any(row['exit_code']!=0 for row in evidence['terminal_records']):
        record('training_failed_requires_diagnosis',guard=evidence);return 1
    env=dict(os.environ,RUN_MPS_ACCEL_TESTS='1')
    record('running_gpu_numerical_tests',guard=evidence)
    with exclusive_diagnostics():
        with open(args.output_dir/'test-mps.log','w') as log:
            completed=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'macos-acceleration/tests'),'-v'],env=env,stdout=log,stderr=subprocess.STDOUT)
    if completed.returncode:
        record('gpu_numerical_tests_failed',exit_code=completed.returncode);return completed.returncode
    if args.numerics_only:
        record('completed_numerics_only',exit_code=0);return 0
    record('running_gpu_benchmarks')
    command=[sys.executable,str(ROOT/'macos-acceleration/experiment.py'),'--device','mps','--mode','all','--batch',str(args.batch),'--repeats',str(args.repeats),'--output',str(args.output_dir/'mps-experiment.json')]
    command+=['--background-note',args.background_note]
    if args.image_list:command+=['--image-list',str(args.image_list)]
    with open(args.output_dir/'mps-experiment.log','w') as log:
        completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    record('completed' if completed.returncode==0 else 'gpu_benchmarks_failed',exit_code=completed.returncode)
    return completed.returncode

if __name__=='__main__':raise SystemExit(main())
