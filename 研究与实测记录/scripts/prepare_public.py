from pathlib import Path
import json,hashlib,requests,math,datetime,collections,subprocess
from PIL import Image,ImageDraw,ImageFont
Q=Path(__file__).resolve().parents[1];pages=json.loads((Q/'sources/OmniDocBench_demo.json').read_text());index={x['name']:x for x in json.loads((Q/'sources/image-index.json').read_text())};sess=requests.Session();chosen=[];key=lambda x:hashlib.sha256(f"public-study-v1:{x[0]['page_info']['image_path']}:{x[1]['anno_id']}".encode()).hexdigest()
def candidates(cat):return [(p,z) for p in pages for z in p['layout_dets'] if z['category_type']==cat and not z.get('ignore')]
for lang in ['simplified_chinese','english']:
 pool=sorted([(p,z) for p,z in candidates('text_block') if p['page_info']['page_attribute']['language']==lang and p['page_info']['page_attribute']['data_source']!='note' and 15<=len(z.get('text',''))<=180 and not any(c in z['text'] for c in ['$', '\\'])],key=key);seen=set()
 for p,z in pool:
  n=p['page_info']['image_path']
  if n in seen:continue
  chosen.append(('printed',p,z));seen.add(n)
  if len(seen)==2:break
for page in [p for p in pages if p['page_info']['page_attribute']['data_source']=='note']:
 pool=sorted([(page,z) for z in page['layout_dets'] if z['category_type']=='text_block' and not z.get('ignore') and 10<=len(z.get('text',''))<=550],key=key)
 chosen += [('handwritten',p,z) for p,z in pool[:2]]
for lang in ['simplified_chinese','english']:
 pool=sorted([(p,z) for p,z in candidates('table') if p['page_info']['page_attribute']['language']==lang and 0<len(z.get('html',''))<=2200],key=key);chosen += [('table',p,z) for p,z in pool[:2]]
for page in [p for p in pages if any(z['category_type']=='equation_isolated' for z in p['layout_dets'])]:
 pool=sorted([(page,z) for z in page['layout_dets'] if z['category_type']=='equation_isolated' and not z.get('ignore') and 0<len(z.get('latex',''))<=180],key=key);chosen += [('formula',p,z) for p,z in pool[:2]]
assert collections.Counter(g for g,p,z in chosen)=={'printed':4,'handwritten':4,'table':4,'formula':4}
samples=[];downloads={}
for i,(group,p,z) in enumerate(chosen,1):
 name=p['page_info']['image_path'];source=Q/'sources'/name
 if not source.exists():
  response=sess.get(index[name]['download_url'],timeout=30);response.raise_for_status();assert len(response.content)<3*1024**2;source.write_bytes(response.content)
 downloads[name]={'url':index[name]['download_url'],'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'bytes':source.stat().st_size}
 im=Image.open(source).convert('RGB');xs=z['poly'][::2];ys=z['poly'][1::2];box=(max(0,math.floor(min(xs))-6),max(0,math.floor(min(ys))-6),min(im.width,math.ceil(max(xs))+6),min(im.height,math.ceil(max(ys))+6));crop=im.crop(box);original=crop.size
 scale=min(1,1280/max(crop.size),math.sqrt(600000/(crop.width*crop.height)))
 if scale<1:crop=crop.resize((max(1,int(crop.width*scale)),max(1,int(crop.height*scale))),Image.Resampling.LANCZOS)
 sid=f'P{i:02}';path=Q/'samples'/f'{sid}.png';crop.save(path)
 task='table' if group=='table' else 'formula' if group=='formula' else 'text';gold=z['html'] if group=='table' else z['latex'] if group=='formula' else z['text']
 samples.append({'id':sid,'kind':group,'task':task,'image':str(path.relative_to(Q)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_page':name,'source_url':index[name]['download_url'],'annotation_id':z['anno_id'],'annotation':z,'ground_truth':gold,'source_attributes':p['page_info']['page_attribute'],'crop_box':box,'original_crop_size':original,'input_size':crop.size,'resize_scale':scale})
manifest={'frozenAt':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':'Official OmniDocBench GitHub demonstration dataset, pinned commit; not the full benchmark and not an independent unseen holdout','sampling':'Fixed sha256(public-study-v1:page:annotation_id), before inference. Printed:2 CN+2 EN from distinct pages, text 15..180 chars and no LaTeX; handwritten:2 text blocks from each of two note pages; tables:2 CN+2 EN HTML<=2200 chars; formulas:2 from each eligible formula page, LaTeX<=180 chars. Six-pixel margin, downscale only if max side>1280 or area>600000. No manual answer edits.','samples':samples,'downloads':downloads};(Q/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print('Frozen',len(samples),'crops',collections.Counter(s['kind'] for s in samples),'source images bytes',sum(d['bytes'] for d in downloads.values()))
for s in samples:print(s['id'],s['kind'],s['input_size'],len(s['ground_truth']),s['source_page'])
names=['ocr-service','glm-ocr-vllm','paddleocr-vl-api','paddleocr-vlm-server'];a=json.loads(subprocess.check_output(['docker','inspect',*names]));fields=lambda z:{'name':z['Name'],'id':z['Id'],'image':z['Config']['Image'],'startedAt':z['State']['StartedAt'],'status':z['State']['Status'],'oomKilled':z['State']['OOMKilled'],'restartCount':z['RestartCount']};(Q/'services-before.json').write_text(json.dumps([fields(z) for z in a],indent=2))
# Contact sheet shows anonymized IDs, group, input, not model outputs.
f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15);out=Image.new('RGB',(1400,4*280),'#edf1f5');draw=ImageDraw.Draw(out)
for i,s in enumerate(samples):
 x=i%4*350;y=i//4*280;im=Image.open(Q/s['image']);im.thumbnail((330,230));out.paste(im,(x+10,y+34));draw.text((x+10,y+7),s['id']+' '+s['kind'],font=f,fill='black')
out.save(Q/'contact-sheet.png')
