import json,os,subprocess,datetime
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'closure-evaluation-plan.json').read_text())
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');env.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
for name,cmd in r['commands']:
 with (p/('closure-'+name+'.log')).open('xb') as f:
  child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
  (p/('closure-'+name+'-start.json')).write_text(json.dumps({'pid':child.pid,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
  code=child.wait()
 (p/('closure-'+name+'-exit.json')).write_text(json.dumps({'code':code,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
 if code: raise SystemExit(code)
print('Closure evaluation completed; no training launched',flush=True)
