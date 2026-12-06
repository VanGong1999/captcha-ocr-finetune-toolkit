import sys,json,base64,threading,urllib.request,time
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'invoice-verifier'))
from invoice_verifier import Runtime,make_server
BEST=Path('/path/to/captcha-assets/new3291-goal-20261206/selected/reviewed3291-canonical-best-v1')
cfg=json.loads((PROJECT/'invoice-verifier/config.local.json').read_text())
runtime=Runtime(cfg['model'],cfg['pipeline_config'],scripts=cfg['scripts'],device='mps',threads=2)
raw=(BEST/'example.png').read_bytes();prompt='请输入验证码图片中蓝色文字'
expected=runtime.predict_bytes(raw,prompt)
server=make_server('127.0.0.1',0,runtime);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
try:
 origin=f'http://127.0.0.1:{server.server_port}'
 with urllib.request.urlopen(origin+'/health',timeout=10) as res:
  if json.load(res)['status']!='ready':raise ValueError('Health check failed')
 payload=json.dumps(dict(image_base64=base64.b64encode(raw).decode(),prompt=prompt)).encode()
 req=urllib.request.Request(origin+'/v1/captcha',data=payload,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=30) as res:result=json.load(res)
 fields=('full_text','full_colors','answer','status','selected_view')
 if any(result['captcha'][k]!=expected[k] for k in fields):raise ValueError('HTTP/local prediction mismatch')
 if result['official_result'] is not False or result['authenticity'] is not None:raise ValueError('Unexpected authenticity claim')
 receipt=dict(status='verified',actual_loopback_http=True,actual_final_mps_model=True,sample_split='val',health='ready',all_five_output_fields_equal=True,external_network_performed=False,official_website_called=False,invoice_fields_used=False)
 (Path(__file__).parent/'selected-release-v1/local-http-api-verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
finally:server.shutdown();server.server_close();worker.join(timeout=5)
