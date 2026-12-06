from pathlib import Path
import json,re,sys,types,csv,statistics,unicodedata,importlib.util
from rapidfuzz.distance import Levenshtein
from lxml import html,etree
Q=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Q/'scripts/vendor'));sys.modules['Levenshtein']=types.SimpleNamespace(distance=Levenshtein.distance)
spec=importlib.util.spec_from_file_location('official_teds',Q/'sources/table_metric.py');ted=importlib.util.module_from_spec(spec);spec.loader.exec_module(ted);scorer=ted.TEDS();structure=ted.TEDS(structure_only=True)
manifest=json.loads((Q/'manifest.json').read_text());samples={s['id']:s for s in manifest['samples']}
def norm(s):return ''.join(unicodedata.normalize('NFKC',s).split())
def clean_model(s):
 s=s.strip();s=re.sub(r'^```(?:html|latex|text|markdown)?\s*','',s);return re.sub(r'\s*```$','',s)
def symbols(s):
 def convert(m):
  out=m.group(1)
  for macro,char in [('\\pm','±'),('\\times','×'),('\\cdot','·'),('\\%','%')]:out=out.replace(macro,char)
  return out
 return re.sub(r'\$([^$]*)\$',convert,s)
def canonical_table(s,render_symbols=False):
 s=clean_model(s);m=re.search(r'<table\b.*?</table\s*>',s,re.S|re.I)
 if not m:return None
 root=html.fromstring(m.group());etree.strip_tags(root,'thead','tbody','tfoot')
 for el in root.iter():
  if el.tag=='th':el.tag='td'
  el.attrib.update({})
  if el.text is not None:el.text=norm(symbols(el.text) if render_symbols else el.text)
  if el.tail is not None:el.tail=norm(symbols(el.tail) if render_symbols else el.tail)
 return '<html><body>'+etree.tostring(root,encoding='unicode',method='html')+'</body></html>'
def table_plain(s):
 root=html.fromstring(s)
 return ''.join(norm(''.join(x.itertext())) for x in root.xpath('.//th|.//td'))
def latex(s):
 s=clean_model(s);s=re.sub(r'^\s*(\$\$|\$|\\\[|\\\()|(?:\$\$|\$|\\\]|\\\))\s*$','',s)
 s=s.replace('\\left','').replace('\\right','')
 s=re.sub(r'\\[,!;:]','',s);return norm(s)
# Sanity checks of the actual upstream scorer and our format normalization.
t='<table><tr><td>A</td><td>B</td></tr></table>';changed='<table><tr><td>A</td><td>C</td></tr></table>';assert scorer.evaluate(canonical_table(t),canonical_table(t))==1;assert 0<scorer.evaluate(canonical_table(t),canonical_table(changed))<1;assert structure.evaluate(canonical_table(t),canonical_table(changed))==1
rows=[];summaries={}
for file in sorted((Q/'responses').glob('*/records.jsonl')):
 engine=file.parent.name
 if engine.endswith('_up3'):continue
 records=[json.loads(x) for x in file.read_text().splitlines()];erows=[]
 for r in records:
  s=samples[r['sample_id']];pred=clean_model(r['text']);expected=s['ground_truth'];gold=norm(expected);value=norm(pred);metrics={}
  if s['task']=='text':metrics={'text_distance':Levenshtein.distance(value,gold),'gold_characters':len(gold),'text_cer':Levenshtein.distance(value,gold)/len(gold),'text_exact':value==gold}
  elif s['task']=='formula':
   a,b=latex(pred),latex(expected);metrics={'latex_distance':Levenshtein.distance(a,b),'gold_characters':len(b),'latex_cer':Levenshtein.distance(a,b)/len(b),'latex_exact':a==b,'note':'Diagnostic string metric, NOT formula CDM or mathematical equivalence.'}
  else:
   gt=table_plain(expected);pt=table_plain(pred) if '<table' in pred.lower() else norm(pred);metrics={'table_plain_cer':Levenshtein.distance(pt,gt)/len(gt),'gold_characters':len(gt),'has_closed_html_table':canonical_table(pred) is not None}
   if engine in ['glm_public','paddlevl_public']:
    h=canonical_table(pred);g=canonical_table(expected);metrics.update(teds=scorer.evaluate(h,g) if h else 0,teds_structure=structure.evaluate(h,g) if h else 0,teds_symbols=scorer.evaluate(canonical_table(pred,True),canonical_table(expected,True)) if h else 0)
   else:metrics.update(teds=None,teds_structure=None)
  record={'engine':engine,'sample_id':s['id'],'group':s['kind'],'task':s['task'],'status':r['status'],'prediction':r['text'],'ground_truth':expected,'seconds':r['elapsed_seconds'],'finish_reason':r.get('finish_reason'),'metrics':metrics,'response_file':f'responses/{engine}/{s["id"]}.json'};rows.append(record);erows.append(record)
 grouped={}
 for group in ['printed','handwritten','table','formula']:
  a=[r for r in erows if r['group']==group];g={'n':len(a),'errors':sum(r['status']!='ok' for r in a),'median_seconds':statistics.median(r['seconds'] for r in a) if a else None}
  if group in ['printed','handwritten']:
   total=sum(r['metrics']['gold_characters'] for r in a);g.update(cer=sum(r['metrics']['text_distance'] for r in a)/total if total else None,exact=sum(r['metrics']['text_exact'] for r in a),gold_characters=total)
  elif group=='table':
   g.update(plain_cer=statistics.mean(r['metrics']['table_plain_cer'] for r in a) if a else None,teds=statistics.mean(r['metrics']['teds'] for r in a) if a and a[0]['metrics']['teds'] is not None else None,teds_structure=statistics.mean(r['metrics']['teds_structure'] for r in a) if a and a[0]['metrics']['teds_structure'] is not None else None,teds_symbols=statistics.mean(r['metrics']['teds_symbols'] for r in a) if a and 'teds_symbols' in a[0]['metrics'] else None)
  else:
   total=sum(r['metrics']['gold_characters'] for r in a);g.update(latex_cer=sum(r['metrics']['latex_distance'] for r in a)/total if total else None,latex_exact=sum(r['metrics']['latex_exact'] for r in a))
  grouped[group]=g
 run=Q/'logs'/f'{engine}-summary.json';summaries[engine]={'groups':grouped,'run':json.loads(run.read_text()) if run.exists() else None,'truncated_finish_reason':sum(r.get('finish_reason')=='length' for r in erows)}
result={'protocol':'Fixed public demo region crops, official annotations, no training; micro text CER (NFKC+whitespace removal, case preserved), TEDS upstream implementation with th->td and section-tag/whitespace canonicalization; LaTeX edit diagnostic, no CDM; NOT full OmniDocBench overall score.','records':rows,'engines':summaries};(Q/'public-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
with (Q/'public-results.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=['engine','sample_id','group','status','seconds','prediction','ground_truth','metrics','response_file']);w.writeheader()
 for r in rows:w.writerow({k:(json.dumps(r[k],ensure_ascii=False) if k=='metrics' else r[k]) for k in w.fieldnames})
print(json.dumps(summaries,ensure_ascii=False,indent=2))
