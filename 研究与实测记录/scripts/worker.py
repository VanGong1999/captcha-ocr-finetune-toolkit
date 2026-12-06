"""Read-only local OCR adapter. Writes ONLY inside this benchmark directory."""
import os,sys,time,json,base64,subprocess,traceback,importlib.util,io,hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='3')
try: os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
except (AttributeError,OSError): pass
Q=Path(__file__).resolve().parents[1]; engine=sys.argv[1]; variant='raw'
from PIL import Image
def available_ram():
 with open('/proc/meminfo') as f:
  return next(int(line.split()[1])*1024 for line in f if line.startswith('MemAvailable:'))
def own_rss():
 with open('/proc/self/statm') as f:return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
meta={'engine':engine,'variant':variant,'python':sys.version,'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'threads':2,'pid':os.getpid()}; start=time.perf_counter();predict=None
if engine.startswith('ddddocr'):
 import onnxruntime as ort
 original=ort.InferenceSession
 def bounded_session(*a,**kw):
  opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;kw['sess_options']=opts
  return original(*a,**kw)
 ort.InferenceSession=bounded_session
 import ddddocr
 model=ddddocr.DdddOcr(beta='beta' in engine,use_gpu=False,show_ad=False)
 meta.update(providers=model.ocr_engine.session.get_providers(),model_path=str(model.ocr_engine.session._model_path))
 predict=lambda data,sample:model.classification(data)
elif engine.startswith('muggle'):
 import muggle_ocr
 model=muggle_ocr.SDK(model_type=muggle_ocr.ModelType.Captcha if 'captcha' in engine else muggle_ocr.ModelType.OCR)
 predict=lambda data,sample:model.predict(image_bytes=data)
elif engine=='fpyzm_legacy':
 import numpy as np
 p=Path('/mnt/sda/tmp/captcha/fpyzm/evaluate_current.py');spec=importlib.util.spec_from_file_location('legacy_eval',p); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);model=module.build_model();tables=[(p.parent/f).read_text() for f in ('string.txt','color.txt')]
 def predict(data,sample):
  im=Image.open(io.BytesIO(data)).convert('RGB').resize((90,35),Image.Resampling.BICUBIC);arr=np.asarray(im,dtype=np.float32)/127.5-1;outputs=model(arr[None],training=False);texts=[''.join(table[i] for i in module.decode(output)[0]) for table,output in zip(tables,outputs)];return {'text':texts[0],'colors':texts[1],'input_resize':[90,35]}
else:
 import requests
 session=requests.Session();session.trust_env=False
meta['initialization_seconds']=time.perf_counter()-start
(Q/'responses'/engine).mkdir(exist_ok=True)
(Q/'responses'/engine/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
samples=json.loads(Path(os.environ.get('RUN_MANIFEST',str(Q/'manifest.json'))).read_text())['samples']; samples=sorted(samples,key=lambda s:s['id'])
with (Q/'responses'/engine/'records.jsonl').open('w',buffering=1) as records:
 for index,s in enumerate(samples):
  source=Q/s['image'];path=source
  if variant=='up4':
   path=Q/'variants'/f'{s["id"]}_up4.png'
   if not path.exists():
    im=Image.open(source).convert('RGB');im.resize((im.width*4,im.height*4),Image.Resampling.LANCZOS).save(path)
  data=path.read_bytes()
  if engine.startswith('ppocr'): time.sleep(.5)
  r={'engine':engine,'sample_id':s['id'],'kind':s['kind'],'input':str(path.relative_to(Q)),'sha256':hashlib.sha256(data).hexdigest(),'status':'ok','started_at':time.time(),'request':{'variant':variant,'batch':1}};tic=time.perf_counter(); raw=None
  try:
   if available_ram()<16*1024**3:raise RuntimeError('SAFETY_STOP host available RAM < 16 GiB')
   if predict:
    raw=predict(data,s);text=raw.get('text','') if isinstance(raw,dict) else str(raw)
   elif engine.startswith('tesseract'):
    args=['tesseract',str(path),'stdout','-l','chi_sim+eng','--psm','6'];r['request']['command']=args
    proc=subprocess.run(args,capture_output=True,text=True,timeout=15);raw={'stdout':proc.stdout,'stderr':proc.stderr,'returncode':proc.returncode}
    if proc.returncode:raise RuntimeError(str(raw))
    text=proc.stdout
   elif engine.startswith('ppocr'):
    r['request']['endpoint']='http://127.0.0.1:50101/ocr'
    busy=session.get('http://127.0.0.1:50101/status',timeout=5).json()
    if busy['running'] or busy['queued']: raise RuntimeError('SKIP_BUSY: pre-existing OCR request in flight')
    response=session.post(r['request']['endpoint'],files={'file':(s['id']+'.png',data,'image/png')},timeout=(5,90));raw={'http_status':response.status_code,'body':response.text};response.raise_for_status();body=response.json();text=''.join(body.get('texts',[]))
   elif engine in ('glm_public','paddlevl_public','glm_public_up3','paddlevl_public_up3'):
    free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines();r['gpu3_free_mib_before']=int(free[3])
    if int(free[3])<6144:raise RuntimeError('SAFETY_STOP GPU3 free < 6144 MiB')
    b64=base64.b64encode(data).decode(); task=s['task']; prompt={'text':'Text Recognition:','table':'Table Recognition:','formula':'Formula Recognition:'}[task]
    if engine.startswith('glm_public'):
     if session.get('http://127.0.0.1:8022/load',timeout=5).json().get('server_load',0):raise RuntimeError('SKIP_BUSY: GLM request in flight')
     payload={'model':'glm-ocr','messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+b64}},{'type':'text','text':prompt}]}],'max_tokens':1024,'temperature':0};endpoint='http://127.0.0.1:8022/v1/chat/completions'
    else:
     payload={'file':b64,'fileType':1,'useDocOrientationClassify':False,'useDocUnwarping':False,'useLayoutDetection':False,'promptLabel':{'text':'ocr','table':'table','formula':'formula'}[task],'maxNewTokens':1024,'minPixels':3136,'maxPixels':600000,'temperature':0,'visualize':False};endpoint='http://127.0.0.1:8014/layout-parsing'
    r['request'].update(endpoint=endpoint,parameters={k:v for k,v in payload.items() if k not in ('file','messages')},prompt=prompt if engine.startswith('glm_public') else {'text':'ocr','table':'table','formula':'formula'}[task],image_bytes=len(data))
    response=session.post(endpoint,json=payload,timeout=(5,90));raw={'http_status':response.status_code,'body':response.text};response.raise_for_status();body=response.json()
    if engine.startswith('glm_public'):text=body['choices'][0]['message']['content'] or '';r['finish_reason']=body['choices'][0].get('finish_reason')
    else:
     if body.get('errorCode',0):raise RuntimeError(body.get('errorMsg',str(body)))
     text='\n'.join(z['markdown']['text'] for z in body['result']['layoutParsingResults'])
   else: raise ValueError('unknown engine '+engine)
   r['text']=text
  except Exception as exc:
   r.update(status='error',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),text='')
  r['elapsed_seconds']=time.perf_counter()-tic;r['worker_rss_bytes']=own_rss();r['raw']=raw
  (Q/'responses'/engine/(s['id']+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2));records.write(json.dumps(r,ensure_ascii=False)+'\n')
  if index<4 or index%10==0 or r['status']!='ok':print(engine,index+1,s['id'],r['status'],round(r['elapsed_seconds'],3),repr(r.get('text',''))[:70],flush=True)
  if r['status']=='error' and ('SAFETY_STOP' in r.get('error','') or 'Timeout' in r.get('error','')):
   print('STOP remaining cases for resource safety / outstanding request',flush=True);break
print('DONE',engine,flush=True)
