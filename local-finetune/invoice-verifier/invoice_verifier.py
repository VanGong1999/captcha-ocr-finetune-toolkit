#!/usr/bin/env python3
"""Private, local invoice/captcha entry points. Network requires explicit --submit."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import platform
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time

FIELDS=('InvCode','InvNum','InvDate','InvCheckCode')
STOP_STATUSES={'rate_limited','website_restriction','official_adapter_unavailable','network_error',
               'requires_manual_review','captcha_error','adapter_error'}
MAX_BODY=3_000_000


def validate_invoice(value):
    if not isinstance(value,dict) or set(value)!=set(FIELDS):raise ValueError('Exactly four invoice fields required')
    patterns=(r'\d{10}|\d{12}|',r'\d{8}|\d{20}',r'\d{8}',r'-?\d+(?:\.\d{1,2})?')
    if any(not isinstance(value[k],str) or len(value[k])>64 or re.fullmatch(p,value[k]) is None for k,p in zip(FIELDS,patterns)):
        raise ValueError('Invalid private invoice format')
    if not value['InvCode'] and len(value['InvNum'])!=20:raise ValueError('Invoice code required for 8-digit invoice number')
    if len(value['InvNum'])==20 and value['InvCode']:raise ValueError('20-digit invoice number requires an empty invoice code')
    try:datetime.strptime(value['InvDate'],'%Y%m%d')
    except ValueError:raise ValueError('Invalid private invoice date') from None
    return dict(value)


def read_invoice(path):
    try:value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except Exception:raise ValueError('Cannot read private invoice JSON') from None
    return validate_invoice(value.get('invoice',value) if isinstance(value,dict) else value)


def read_invoice_csv(path):
    try:
        with Path(path).open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            if reader.fieldnames!=list(FIELDS):raise ValueError()
            return [validate_invoice(row) for row in reader]
    except Exception:raise ValueError('Invalid private invoice CSV; expected four columns in documented order') from None


def verify_invoice(invoice,*,submit=False,runtime=None,driver=None):
    private=validate_invoice(invoice)
    if not submit:
        return dict(status='dry_run',authenticity=None,official_result=False,network_performed=False,
                    field_validation='passed',submit_required=True)
    if driver is None:
        return dict(status='official_adapter_unavailable',authenticity=None,official_result=False,
                    network_performed=False)
    if runtime is None:raise ValueError('Local captcha runtime required for submission')
    return driver.verify(private,runtime)


def verify_batch(invoices,*,submit=False,runtime=None,driver=None,interval=75,sleeper=time.sleep):
    if not math.isfinite(interval) or interval<0 or (submit and interval<60):
        raise ValueError('Real website batch interval must be at least 60 seconds; default is 75')
    results=[];reason=None
    for index,invoice in enumerate(invoices,1):
        if submit and results:sleeper(interval)
        result=verify_invoice(invoice,submit=submit,runtime=runtime,driver=driver)
        results.append(dict(row=index,**result))
        if result['status'] in STOP_STATUSES:reason=result['status'];break
    return dict(status='stopped' if reason else 'finished',processed=len(results),stopped_reason=reason,results=results,
                automatic_retries=False)


def captcha_result(runtime,raw,prompt):
    if runtime is None:raise ValueError('Configure local model and pipeline first')
    return dict(status='captcha_suggestion',captcha=runtime.predict_bytes(raw,prompt),
                authenticity=None,official_result=False)


class Runtime:
    """One model load per process; batched views use the existing evaluated decoder."""
    def __init__(self,model,pipeline,*,device='cpu',scripts=None,threads=2):
        started=time.perf_counter()
        self.lock=threading.Lock();self.device=device
        script_dir=Path(scripts) if scripts else Path(__file__).resolve().parents[1]/'scripts'
        if not script_dir.is_dir():raise ValueError('Runtime scripts directory missing; supply --scripts')
        sys.path.insert(0,str(script_dir.resolve()))
        import torch
        import cv2
        import numpy as np
        from mps_ocr import load_model,prepare_image,synchronize
        from colors import filter_color
        from tax_captcha import parse_prompt
        from full_data_predict import validate_pipeline,predict_from_probabilities
        if threads<1:raise ValueError('Positive thread count required')
        torch.set_num_threads(threads)
        self.torch,self.cv2,self.np=torch,cv2,np
        self.prepare,self.sync,self.filter_color,self.parse_prompt=prepare_image,synchronize,filter_color,parse_prompt
        self.decode=predict_from_probabilities
        self.model,self.characters=load_model(Path(model),'cpu')
        self.config=validate_pipeline(json.loads(Path(pipeline).read_text()),self.characters)
        def sha(path):
            with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
        self.identity=dict(pipeline_sha256=sha(Path(pipeline)),torch_version=torch.__version__,
            model_weight_sha256={p.name:sha(p) for p in sorted(Path(model).glob('*.safetensors'))},
            machine=platform.machine(),logical_cpu_count=os.cpu_count(),threads=threads)
        self.model.to(device);self.model.eval();self.sync(device)
        self.cold_start_ms=(time.perf_counter()-started)*1000

    def predict_bytes(self,raw,prompt):return self.predict_batch([(raw,prompt)])[0]

    def predict_batch(self,items):
        if not items:raise ValueError('Empty batch')
        with self.lock:
            begin=time.perf_counter();metadata=[];views=[]
            for raw,prompt in items:
                if not isinstance(raw,bytes) or not 0<len(raw)<=2_000_000:raise ValueError('Bounded image bytes required')
                image=self.cv2.imdecode(self.np.frombuffer(raw,dtype=self.np.uint8),self.cv2.IMREAD_COLOR)
                if image is None or image.shape[0]*image.shape[1]>2_000_000:raise ValueError('Invalid bounded image')
                mode=self.parse_prompt(prompt);index=len(views);prepared=[self.prepare(image,'bgr')];present=True
                if mode!='all':
                    masked,present=self.filter_color(image,mode);prepared.append(self.prepare(masked,'bgr'))
                views.extend(p[0] for p in prepared)
                metadata.append((image,mode,index,[p[1] for p in prepared],present))
            pre=time.perf_counter();self.sync(self.device);inference_begin=time.perf_counter()
            with self.torch.inference_mode():
                outputs=self.model(self.torch.from_numpy(self.np.stack(views)).to(self.device)).last_hidden_state.float().cpu().numpy()
            self.sync(self.device);post=time.perf_counter();results=[]
            for image,mode,index,widths,present in metadata:
                results.append(self.decode(image,outputs[index],None if mode=='all' else outputs[index+1],self.characters,
                    mode,self.config,resized_widths=widths,mask_present=present))
            end=time.perf_counter();count=len(items)
            phases=dict(preprocess=(pre-begin)*1000/count,inference=(post-inference_begin)*1000/count,
                        postprocess=(end-post)*1000/count,total=(end-begin)*1000/count)
            for result in results:
                result['timings_ms']=dict(phases)
                result['timing_basis']='amortized_batch_per_image'
                result['batch_images']=count;result['batch_model_views']=len(views)
            return results


def percentile(values,q):
    values=sorted(values);position=(len(values)-1)*q;lo=math.floor(position);hi=math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)


def benchmark(runtime,items,*,repeats=5,warmup=2,batch_size=1,source='synthetic'):
    if source not in ('synthetic','val'):raise ValueError('Benchmark source must explicitly be synthetic or val')
    if not items or repeats<1 or warmup<0 or batch_size<1:raise ValueError('Invalid benchmark counts')
    for _ in range(warmup):runtime.predict_batch(items[:batch_size])
    phases={key:[] for key in ('preprocess','inference','postprocess','total')};batch_latencies=[]
    started=time.perf_counter()
    for _ in range(repeats):
        for start in range(0,len(items),batch_size):
            before=time.perf_counter();results=runtime.predict_batch(items[start:start+batch_size])
            batch_latencies.append((time.perf_counter()-before)*1000)
            for result in results:
                for key in phases:phases[key].append(result['timings_ms'][key])
    wall=time.perf_counter()-started;samples=len(phases['total'])
    summary=lambda xs:dict(mean=statistics.mean(xs),p50=percentile(xs,.5),p95=percentile(xs,.95))
    return dict(schema='invoice-captcha-benchmark-v1',source=source,samples=samples,unique_images=len(items),
                repeats=repeats,warmup_batches=warmup,batch_size=batch_size,device=runtime.device,
                cold_start_ms=runtime.cold_start_ms,runtime_identity=getattr(runtime,'identity',{}),phase_ms_per_image={k:summary(xs) for k,xs in phases.items()},
                timing_basis='amortized_batch_per_image',batch_latency_ms=summary(batch_latencies),
                measured_wall_seconds=wall,throughput_images_per_second=samples/wall,
                official_end_to_end_measured=False,includes_image_file_io=False,
                includes_image_decode=True,accuracy_measured=False)


def dispatch_api(path,payload,runtime):
    if not isinstance(payload,dict):raise ValueError('JSON object required')
    if path=='/v1/invoice':
        if set(payload)-{'invoice','submit'}:raise ValueError('Unknown request fields')
        if payload.get('submit',False) is not False:raise ValueError('HTTP invoice endpoint supports dry-run only; use explicit local CLI --submit')
        return verify_invoice(payload.get('invoice'))
    if path=='/v1/captcha':
        if set(payload)!={'image_base64','prompt'}:raise ValueError('image_base64 and prompt required')
        try:raw=base64.b64decode(payload['image_base64'],validate=True)
        except Exception:raise ValueError('Invalid image base64') from None
        return captcha_result(runtime,raw,payload['prompt'])
    raise ValueError('Unknown endpoint')


def make_server(host,port,runtime):
    if host not in ('127.0.0.1','localhost'):raise ValueError('Only local loopback binding supported')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass  # Never emit URLs, bodies, invoice fields or session tokens.
        def reply(self,status,result):
            data=json.dumps(result,ensure_ascii=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('Access-Control-Allow-Origin','null-disabled')
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            self.reply(200 if self.path=='/health' else 404,{'status':'ready' if runtime else 'invoice_dry_run_only'} if self.path=='/health' else {'error':'unknown_endpoint'})
        def do_POST(self):
            # A browser on an unrelated origin must not turn localhost into an invoice proxy.
            if self.headers.get('Origin') or self.headers.get('Content-Type','').split(';')[0]!='application/json':
                self.reply(403,{'error':'local_json_clients_only'});return
            try:
                count=int(self.headers.get('Content-Length','0'))
                if not 0<count<=MAX_BODY:raise ValueError()
                result=dispatch_api(self.path,json.loads(self.rfile.read(count)),runtime)
            except Exception:self.reply(400,{'error':'invalid_request_or_runtime_failure'});return
            self.reply(200,result)
    class Server(ThreadingHTTPServer):
        daemon_threads=True
        def get_request(self):
            sock,address=super().get_request();sock.settimeout(15);return sock,address
    return Server((host,port),Handler)


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path);parser.add_argument('--pipeline-config',type=Path)
    parser.add_argument('--scripts',type=Path);parser.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    parser.add_argument('--threads',type=int,default=2);parser.add_argument('--output',type=Path)
    sub=parser.add_subparsers(dest='command',required=True)
    single=sub.add_parser('verify');single.add_argument('--invoice',type=Path,required=True)
    batch=sub.add_parser('batch');batch.add_argument('--csv',type=Path,required=True);batch.add_argument('--interval',type=float,default=75)
    for child in (single,batch):
        child.add_argument('--submit',action='store_true');child.add_argument('--official-profile',type=Path)
        child.add_argument('--headed',action='store_true')
    captcha=sub.add_parser('captcha');captcha.add_argument('--image',type=Path,required=True);captcha.add_argument('--prompt',required=True)
    serve=sub.add_parser('serve');serve.add_argument('--host',default='127.0.0.1');serve.add_argument('--port',type=int,default=8765)
    bench=sub.add_parser('benchmark');bench.add_argument('--manifest',type=Path)
    bench.add_argument('--source',choices=('synthetic','val'),default='synthetic')
    bench.add_argument('--samples',type=int,default=16);bench.add_argument('--repeats',type=int,default=5)
    bench.add_argument('--warmup',type=int,default=2);bench.add_argument('--batch-size',type=int,default=1)
    sub.add_parser('doctor')
    return parser


def load_runtime(args):
    if not args.model or not args.pipeline_config:raise ValueError('Supply --model and --pipeline-config')
    return Runtime(args.model,args.pipeline_config,device=args.device,scripts=args.scripts,threads=args.threads)


def benchmark_items(args,runtime):
    if args.source=='val':
        if not args.manifest:raise ValueError('Explicit VAL manifest required')
        # A purpose-built manifest only: no automatic training/test dataset discovery.
        value=json.loads(args.manifest.read_text())
        if value.get('split')!='val' or not isinstance(value.get('items'),list):raise ValueError('Explicit split=val manifest required')
        return [((args.manifest.parent/row['image']).read_bytes(),row['prompt']) for row in value['items']]
    if args.manifest:raise ValueError('Synthetic mode does not accept a dataset manifest')
    if not 1<=args.samples<=10000:raise ValueError('samples must be 1..10000')
    items=[]
    for index in range(args.samples):
        image=runtime.np.full((50,120,3),255,dtype=runtime.np.uint8)
        runtime.cv2.putText(image,str(1000+index%9000),(3,36),runtime.cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
        ok,encoded=runtime.cv2.imencode('.png',image)
        if not ok:raise ValueError('Synthetic image encoding failed')
        items.append((encoded.tobytes(),'请输入验证码文字'))
    return items


def main(argv=None):
    args=build_parser().parse_args(argv)
    try:
        if args.command=='doctor':
            import importlib.util
            result=dict(status='checked',python=f'{sys.version_info.major}.{sys.version_info.minor}',
                dependencies={m:importlib.util.find_spec(m) is not None for m in ('torch','cv2','numpy','transformers','playwright')},
                automatic_install=False,network_performed=False)
        elif args.command in ('verify','batch'):
            driver=None;runtime=None
            if args.submit and args.official_profile:
                from official_driver import ReviewedBrowserDriver
                driver=ReviewedBrowserDriver.from_file(args.official_profile,headed=args.headed)
                runtime=load_runtime(args)
            if args.command=='verify':result=verify_invoice(read_invoice(args.invoice),submit=args.submit,runtime=runtime,driver=driver)
            else:result=verify_batch(read_invoice_csv(args.csv),submit=args.submit,runtime=runtime,driver=driver,interval=args.interval)
        elif args.command=='serve':
            runtime=load_runtime(args) if args.model or args.pipeline_config else None
            server=make_server(args.host,args.port,runtime)
            print(json.dumps(dict(status='listening',host=args.host,port=server.server_port)),flush=True)
            try:server.serve_forever()
            except KeyboardInterrupt:pass
            finally:server.server_close()
            return 0
        else:
            runtime=load_runtime(args)
            if args.command=='captcha':result=captcha_result(runtime,args.image.read_bytes(),args.prompt)
            else:
                result=benchmark(runtime,benchmark_items(args,runtime),repeats=args.repeats,warmup=args.warmup,
                                 batch_size=args.batch_size,source=args.source)
        serialized=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
        if args.output:
            # Explicit local report only. No input path, invoice fields or tokens are included.
            descriptor=os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
            with os.fdopen(descriptor,'w') as stream:stream.write(serialized)
        else:print(serialized,end='')
        return 0
    except Exception:
        print(json.dumps({'status':'error','error':'Operation failed; check local input format, configured model and reviewed profile. Input details are intentionally omitted.'}),file=sys.stderr)
        return 2

if __name__=='__main__':raise SystemExit(main())
