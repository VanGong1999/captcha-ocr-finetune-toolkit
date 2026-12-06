"""Serial benchmark supervisor; never starts/stops Docker services."""
import os,time,json,sys,subprocess,signal
from pathlib import Path
import psutil
Q=Path(__file__).resolve().parents[1];GiB=1024**3
engines=['tesseract_public','ppocr_public','ddddocr_default','ddddocr_beta','muggle_ocr_cpu','muggle_captcha_cpu','fpyzm_legacy','glm_public','paddlevl_public']
if len(sys.argv)>1:engines=sys.argv[1:]
policy={'concurrency':1,'batch':1,'cpu_child_rss_limit_gib':6,'host_available_floor_gib':16,'gpu3_free_floor_mib':6144,'request_timeout_seconds':90,'max_output_tokens':1024,'new_gpu_models':0,'service_lifecycle':'Reuse previously running local services only; no Docker start/stop/restart; temporary CPU child processes exit after each engine.','normalization':'Public text: NFKC and whitespace removal, case preserved. Formula: token spelling edit distance diagnostic, not CDM. Tables: official TEDS scorer with documented HTML normalization.'}
(Q/'resource-policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2))
for engine in engines:
 output=Q/'responses'/engine/'records.jsonl'
 if output.exists():raise RuntimeError('Refuse to overwrite existing records: '+str(output))
 py='/mnt/sda/tmp/.venv-muggle-ocr/bin/python' if engine.startswith('muggle') else '/home/ubuntu/miniconda3/bin/python3'
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1')
 with (Q/'logs'/f'{engine}.log').open('w') as log,(Q/'logs'/f'{engine}-resources.jsonl').open('w',buffering=1) as resource:
  print('START',engine,flush=True);t=time.monotonic();p=subprocess.Popen([py,str(Q/'scripts/worker.py'),engine],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);root=psutil.Process(p.pid);reason=None;peak=0;minimum=10**30;gpu=[];last_gpu=0
  while p.poll() is None:
   try:
    children=root.children(recursive=True);rss=sum(z.memory_info().rss for z in [root]+children if z.is_running())
   except (psutil.NoSuchProcess,psutil.AccessDenied):rss=0
   available=psutil.virtual_memory().available;peak=max(peak,rss);minimum=min(minimum,available)
   if time.monotonic()-last_gpu>3:
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,timeout=3).strip();last_gpu=time.monotonic()
    except Exception as e:gpu=str(e)
   resource.write(json.dumps({'time':time.time(),'worker_tree_rss_bytes':rss,'host_available_bytes':available,'gpu_csv':gpu})+'\n')
   if rss>6*GiB:reason='worker_tree_rss_limit'
   if available<16*GiB:reason='host_available_floor'
   if time.monotonic()-t>600:reason='engine_timeout_600s'
   if reason:
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
    break
   time.sleep(.5)
  code=p.wait();summary={'engine':engine,'returncode':code,'termination_reason':reason,'wall_seconds':time.monotonic()-t,'worker_tree_peak_rss_bytes':peak,'min_host_available_bytes':minimum,'ended_at':time.time()};(Q/'logs'/f'{engine}-summary.json').write_text(json.dumps(summary,indent=2));print('END',json.dumps(summary),flush=True)
 if reason=='host_available_floor':break
