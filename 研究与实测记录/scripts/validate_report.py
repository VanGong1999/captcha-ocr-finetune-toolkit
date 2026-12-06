from pathlib import Path
from html.parser import HTMLParser
import json,base64,hashlib,csv,math
from PIL import Image
from rapidfuzz.distance import Levenshtein
import unicodedata
Q=Path(__file__).resolve().parents[1];public=json.loads((Q/'public-results.json').read_text());m=json.loads((Q/'manifest.json').read_text());ss={s['id']:s for s in m['samples']};ss.update({s['id']:s for s in json.loads((Q/'followup-manifest.json').read_text())['samples']});allrows=[]
for p in (Q/'responses').glob('*/records.jsonl'):
 a=[json.loads(l) for l in p.read_text().splitlines()];assert len({r['sample_id'] for r in a})==len(a)
 for r in a:
  assert r==json.loads((p.parent/(r['sample_id']+'.json')).read_text());assert hashlib.sha256((Q/r['input']).read_bytes()).hexdigest()==r['sha256'];assert r['status']=='ok';assert r['sample_id'] in ss
 allrows+=a
assert len(allrows)==147 and len(public['records'])==144 and len(public['engines'])==9
assert len(list(csv.DictReader((Q/'public-results.csv').open(encoding='utf-8-sig'))))==144
norm=lambda s:''.join(unicodedata.normalize('NFKC',s).split())
for e,d in public['engines'].items():
 assert d['run']['returncode']==0 and d['run']['termination_reason'] is None
 for group in ['printed','handwritten']:
  r=[r for r in public['records'] if r['engine']==e and r['group']==group];ed=sum(Levenshtein.distance(norm(x['prediction']),norm(ss[x['sample_id']]['ground_truth'])) for x in r);n=sum(len(norm(ss[x['sample_id']]['ground_truth'])) for x in r);assert len(r)==4;assert math.isclose(ed/n,d['groups'][group]['cer'])
 for group in ['table','formula']:assert d['groups'][group]['n']==4
for s in ss.values():
 assert hashlib.sha256((Q/s['image']).read_bytes()).hexdigest()==s['sha256'];im=Image.open(Q/s['image']);assert max(im.size)<=1280 and im.width*im.height<=600000
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.links=[];self.ids=[];self.images=0;self.text=[]
 def handle_starttag(self,tag,attrs):
  d=dict(attrs)
  if 'id' in d:self.ids.append(d['id'])
  if tag=='a':self.links.append(d['href'])
  if tag=='img':assert base64.b64decode(d['src'].split(',')[1],validate=True).startswith(b'\x89PNG\r\n\x1a\n');self.images+=1
 def handle_data(self,data):self.text.append(data)
p=Parser();p.feed((Q/'OCR特点与实际效果对比报告.html').read_text());assert p.images==16
for link in p.links:
 if link.startswith('#'):assert link[1:] in p.ids
 elif not link.startswith('https://'):assert (Q/link).is_file(),link
assert len(p.ids)==len(set(p.ids))==10
v=json.loads((Q/'verification.json').read_text());assert v['formal_calls']==144 and v['diagnostic_calls']==3 and not v['active_benchmark_workers'];assert v['all_call_status_ok'] and v['no_supervisor_resource_kills'];assert all(v[x] for x in ['frozen_input_hashes_unchanged','downloaded_source_image_hashes_unchanged','official_annotations_unchanged','borrowed_old_datasets_weights_code_unchanged','original_local_captcha_files_unchanged','previous_benchmark_all_registered_files_unchanged'])
print(json.dumps({'validation':'PASS','formal_cases':144,'diagnostic_cases':3,'engines':9,'images':p.images,'links':len(p.links),'sections':len(p.ids),'report_visible_characters':sum(map(len,p.text))},ensure_ascii=False))
