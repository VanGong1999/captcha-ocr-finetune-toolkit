"""Two specified sequential TRAIN/VAL CPU controls; no test, override, network or grid expansion."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys,time
project=Path.cwd()/'local-finetune'
base=project/'reports/new3291-20261206/decoder-controls-epoch002-v1'
cache=Path('/path/to/captcha-assets/new3291-goal-20261206/eval-cache/reviewed3291-epoch-002-v1')
python=project/'.venv/bin/python';script=project/'scripts/full_data_evaluate.py';entry=base/'cpu_decode_entry.py'
def digest(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
manifest=json.loads((cache/'manifest.json').read_text())
assert (cache/'exit-code.txt').read_text().strip()=='0'
cache_exit=json.loads((project/'reports/new3291-20261206/checkpoint-canonical/epoch-002-cache-exit.json').read_text())
assert cache_exit['exit_code']==0
splits=dict(Counter(r['row']['split'] for r in manifest['records']))
assert splits=={'train':3501,'val':594} and len(manifest['records'])==4095
assert manifest['top_k']>=16 and manifest['checkpoint_sha256']=='b7316ed2e35cb55d7b082805e02d0ad5f5acf1f92d7d71750ab9be7b7a5a1056'
assert 'TRAIN-only' in manifest['tax_vocabulary_policy']
threads={name:'1' for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENCV_FOR_THREADS_NUM']}
threads['OMP_DYNAMIC']='FALSE'
decode_env=dict(os.environ);decode_env.update(threads)
preflight=dict(verified=True,utc=utc(),cache_exit_code=0,cache_manifest_sha256=digest(cache/'manifest.json'),cache_checkpoint_sha256=manifest['checkpoint_sha256'],rows=4095,splits=splits,top_k=16,beam_width=8,tax_allowed_classes=len(manifest['tax_allowed_indices']),tax_vocabulary_policy=manifest['tax_vocabulary_policy'],test_evaluated=False,overrides=None,thread_limits=threads,source_script_sha256=digest(script),entry_sha256=digest(entry),runner_sha256=digest(Path(__file__)))
save(base/'preflight.json',preflight)
results={}
for method in ['tax_greedy','tax_beam_length']:
 output=base/method
 assert not output.exists(),'refusing to overwrite an existing control output'
 command=[str(python),'-u',str(entry),str(script),'decode','--cache',str(cache),'--out',str(output),'--method',method,'--beam-width','8','--top-k','16']
 started=time.monotonic()
 with (base/(method+'.log')).open('w') as log:
  process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=decode_env,cwd=str(project.parent))
  start=dict(method=method,pid=process.pid,utc=utc(),command=command,thread_limits=threads,cache_manifest_sha256=preflight['cache_manifest_sha256'],checkpoint_sha256=manifest['checkpoint_sha256'],test_evaluated=False,override=None)
  save(base/(method+'-start.json'),start)
  print(json.dumps(dict(started=method,pid=process.pid,utc=start['utc']),ensure_ascii=False),flush=True)
  code=process.wait()
 stop=dict(method=method,pid=process.pid,utc=utc(),exit_code=code,seconds=time.monotonic()-started)
 if code==0:
  metrics=json.loads((output/'metrics.json').read_text())
  assert metrics['train']['n']==3501 and metrics['val']['n']==594 and not metrics['test_evaluated'] and metrics['override_sha256'] is None
  assert metrics['calibration_split']=='train only' and metrics['cache_manifest_sha256']==preflight['cache_manifest_sha256']
  stop['output_sha256']={n:digest(output/n) for n in ['metrics.json','calibration.json','predictions.json']}
  stop['runtime_sources_sha256']=metrics['runtime_sources_sha256']
  results[method]=metrics
 save(base/(method+'-exit.json'),stop)
 print(json.dumps(stop,ensure_ascii=False),flush=True)
 if code:raise SystemExit(code)
assert results['tax_greedy']['runtime_sources_sha256']==results['tax_beam_length']['runtime_sources_sha256']
assert digest(cache/'manifest.json')==preflight['cache_manifest_sha256'] and digest(script)==preflight['source_script_sha256']
summary=dict(verified=True,cache_manifest_sha256=preflight['cache_manifest_sha256'],checkpoint_sha256=manifest['checkpoint_sha256'],train_rows=3501,val_rows=594,test_evaluated=False,override=None,methods={k:{'method':v['method'],'beam_width':v['beam_width'],'top_k':v['top_k'],'train':v['train'],'val':v['val'],'calibration_split':v['calibration_split'],'seconds':v['seconds'],'runtime_sources_sha256':v['runtime_sources_sha256']} for k,v in results.items()})
save(base/'controls-summary.json',summary)
print(json.dumps({'completed':True,'methods':{k:{'train_full':v['train']['full_exact'],'train_business':v['train']['business_exact'],'val_full':v['val']['full_exact'],'val_business':v['val']['business_exact']} for k,v in results.items()}},ensure_ascii=False,indent=2),flush=True)
