import os,json,subprocess,time,datetime
from pathlib import Path
p=Path(__file__).resolve().parent
plan=json.loads((p/'first-training-plan.json').read_text())
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');env.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 while not (p/'baseline-cache-exit.json').exists():
  try:os.kill(plan['baseline_cache_pid'],0)
  except ProcessLookupError:raise RuntimeError('Baseline cache process absent without terminal receipt; inspect before launching')
  time.sleep(3)
 assert json.loads((p/'baseline-cache-exit.json').read_text())['exit_code']==0
 for stage,args in [('baseline-decode',plan['baseline_decode_command']),('train',plan['training_command'])]:
  with (p/(stage+'.log')).open('xb') as f:
   child=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,env=env)
   (p/(stage+'-start.json')).write_text(json.dumps({'pid':child.pid,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':args}))
   code=child.wait()
  (p/(stage+'-exit.json')).write_text(json.dumps({'exit_code':code,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
  if code:raise SystemExit(code)
finally:
 if awake.poll() is None:awake.terminate()
