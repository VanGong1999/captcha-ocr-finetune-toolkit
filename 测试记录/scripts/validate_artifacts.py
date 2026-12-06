from pathlib import Path
from html.parser import HTMLParser
import json,csv,hashlib,base64
Q=Path(__file__).resolve().parents[1]
manifest=json.loads((Q/'manifest.json').read_text());summary=json.loads((Q/'summary.json').read_text());samples={s['id']:s for s in manifest['samples']};assert len(samples)==57
records=[]
for p in (Q/'responses').glob('*/records.jsonl'):
 rows=[json.loads(l) for l in p.read_text().splitlines()];assert len({r['sample_id'] for r in rows})==len(rows);records+=rows
 for r in rows:
  exact=json.loads((p.parent/(r['sample_id']+'.json')).read_text());assert r==exact;assert hashlib.sha256((Q/r['input']).read_bytes()).hexdigest()==r['sha256']
assert len(records)==741
assert summary['total_records']==len(records)
for e,d in summary['engines'].items():
 rows=[r for r in records if r['engine']==e];assert len(rows)==57;assert all(r['status']=='ok' for r in rows);assert d['run']['returncode']==0 and d['run']['termination_reason'] is None
 for kind,metric in d['groups'].items():
  subset=[r for r in rows if r['kind']==kind];assert metric['attempted']==len(subset)
  if kind!='real':
   strict=sum(''.join(r['text'].split())==samples[r['sample_id']]['expected_all'] for r in subset);ci=sum(''.join(r['text'].split()).lower()==samples[r['sample_id']]['expected_all'].lower() for r in subset)
   assert metric['strict_correct']==strict and metric['case_insensitive_correct']==ci
assert len(list(csv.DictReader((Q/'results.csv').open(encoding='utf-8-sig'))))==len(records)
class Check(HTMLParser):
 links=[];images=0
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if tag=='a':self.links.append(a['href'])
  if tag=='img':
   b=base64.b64decode(a['src'].split(',')[1],validate=True);assert b.startswith(b'\x89PNG\r\n\x1a\n');self.images+=1
p=Check();p.feed((Q/'OCR测试报告.html').read_text());assert p.images==57
for link in p.links:assert (Q/link).is_file(),link
v=json.loads((Q/'verification.json').read_text());assert v['frozen_sample_hashes_unchanged'] and v['original_current_sample_hashes_unchanged'] and v['borrowed_datasets_weights_code_hashes_unchanged'] and v['source_git_status_unchanged'];assert not v['active_benchmark_worker_or_supervisor_processes']
print(json.dumps({'formal_configurations':len(summary['engines']),'formal_cases':57*len(summary['engines']),'retained_trial_cases':len(records)-57*len(summary['engines']),'csv_records':len(records),'embedded_images':p.images,'verified_links':len(p.links),'status':'PASS'},ensure_ascii=False))
