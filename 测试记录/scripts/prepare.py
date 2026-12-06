from pathlib import Path
import json,hashlib,collections,subprocess,datetime
import numpy as np
from PIL import Image
Q=Path(__file__).resolve().parents[1]; P=Path('/mnt/sda/tmp/captcha/fpyzm')
m=json.loads((Q/'manifest.json').read_text()); x=np.load(P/'datasets/test/inputs.npy',mmap_mode='r'); y=np.load(P/'datasets/test/labels_str.npy').astype(int); c=np.load(P/'datasets/test/labels_color.npy').astype(int); table=(P/'string.txt').read_text(); ct=(P/'color.txt').read_text();g=collections.defaultdict(list)
for i, row in enumerate(y):
 s=''.join(table[v] for v in row); typ='latin' if s.isascii() else 'chinese' if all('\u4e00'<=v<='\u9fff' for v in s) else 'mixed';g[typ].append(i)
for r in m['samples']:
 if r['kind']=='real':r['truth_status']='unlabelled_not_scored'
for typ in ('latin','mixed','chinese'):
 ids=sorted(g[typ],key=lambda i:hashlib.sha256(f'ocr-benchmark-v1:{i}'.encode()).hexdigest())[:12]
 for i in ids:
  sid=f'L{sum(r["kind"]=="legacy_labelled" for r in m["samples"])+1:02}'
  a=np.clip(np.rint((x[i]+1)*127.5),0,255).astype('uint8'); file=Q/'samples'/f'{sid}.png'; Image.fromarray(a).save(file)
  s=''.join(table[v] for v in y[i]); colors=''.join(ct[v] for v in c[i]); chosen=ct[int(c[i][0])]
  m['samples'].append(dict(id=sid,kind='legacy_labelled',stratum=typ,source=str(P/'datasets/test/inputs.npy'),source_index=i,image=f'samples/{sid}.png',sha256=hashlib.sha256(file.read_bytes()).hexdigest(),truth_status='bundled_label_not_independently_relabelled',expected_all=s,expected_colors=colors,color_instruction={'红':'red','黄':'yellow','蓝':'blue','黑':'black'}[chosen],expected_target=''.join(a for a,b in zip(s,colors) if b==chosen)))
m['legacyProvenance']={'population':{k:len(v) for k,v in g.items()},'selection':'sha256(ocr-benchmark-v1:index) sort; up to 12 per latin/mixed/chinese stratum; all 7 Chinese included','origin':'bundled datasets/test; pretreat.py documents annotated get_captcha PNG conversion; exact collection date and independence from weights not established','imageRecovery':'round((normalized+1)*127.5), uint8; no generative modification','warning':'Stratified slice does not represent natural class proportions; legacy specialist may share training domain. No site-level success metric.'}
m['labelFreezeAt']=datetime.datetime.now(datetime.timezone.utc).isoformat();(Q/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
names=['ocr-service','glm-ocr-vllm','paddleocr-vl-api','paddleocr-vlm-server']
raw=json.loads(subprocess.check_output(['docker','inspect',*names])); snap=[{'name':z['Name'],'id':z['Id'],'image':z['Config']['Image'],'startedAt':z['State']['StartedAt'],'status':z['State']['Status'],'oomKilled':z['State']['OOMKilled'],'restartCount':z['RestartCount'],'memoryLimit':z['HostConfig']['Memory'],'initPid':z['State']['Pid']} for z in raw]
(Q/'services-before.json').write_text(json.dumps(snap,indent=2)); print('prepared',len(m['samples']),'samples',collections.Counter(r['kind'] for r in m['samples']))
# Capture hashes for the borrowed original datasets/weights without changing them.
files=[P/'datasets/test'/n for n in ('inputs.npy','labels_str.npy','labels_color.npy')]+[P/'model/fpyzm_ctc_weights.h5',P/'string.txt',P/'color.txt',P/'evaluate_current.py']
(Q/'borrowed-files-before.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
