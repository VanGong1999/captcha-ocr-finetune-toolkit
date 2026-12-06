"""Read-only full annotation audit. Test label contents are never accessed/reported.
Run from outputs/ocr: local-finetune/.venv/bin/python local-finetune/reports/full-data-goal-20261201/data-audit/audit.py
"""
from pathlib import Path
from collections import Counter, defaultdict
import json, hashlib, sys, unicodedata
import numpy as np
from PIL import Image
import cv2
ROOT=Path.cwd(); DATA=ROOT/'local-finetune/data/real-v1'; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'local-finetune/scripts'))
from tax_captcha import answer_for,requested_mode
from pipeline import validate_label
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((DATA/'manifest.json').read_text()); by_id={r['id']:r for r in manifest}
versions=defaultdict(list); counts=Counter(); latest_status={}; malformed=[]; unknown=[]
for n,line in enumerate((DATA/'annotations.jsonl').read_text().splitlines(),1):
 try:d=json.loads(line)
 except Exception as e:malformed.append({'line':n,'error':str(e)});continue
 id=d.get('id'); r=by_id.get(id)
 if not r:unknown.append({'line':n,'id':id});continue
 # For test only status and identifier are used. Do not retain its label dict.
 latest_status[id]=d.get('status')
 if r['split'] in ('train','val'):versions[id].append((n,d))
latest={id:v[-1][1] for id,v in versions.items()}; vocab=set((ROOT/'local-finetune/vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt').read_text().splitlines())|{' '}
issues=[]; modes=[]; distributions={}; history_changes=[]
for split in ('train','val'):
 rows=[(by_id[i],d) for i,d in latest.items() if by_id[i]['split']==split and d.get('status')=='reviewed']
 chars=Counter(); colors=Counter(); targets=Counter(); lengths=Counter(); alens=Counter(); joint=Counter(); categories=Counter(); empty=[]; lower=[]; nonalnum=[]
 for r,d in rows:
  id=r['id']; text=d.get('text',''); cs=d.get('colors',[]); target=d.get('target_color'); ans=d.get('answer')
  try:validate_label(r,d,vocab)
  except Exception as e:issues.append({'id':id,'split':split,'error':str(e),'label':d})
  chars.update(text);colors.update(cs);targets.update([target]);lengths.update([len(text)]);alens.update([len(ans or '')]);joint.update(f'{c}|{col}' for c,col in zip(text,cs));categories.update(unicodedata.category(c) for c in text)
  if not ans:empty.append(id)
  if any('a'<=c<='z' for c in text):lower.append({'id':id,'text':text})
  if any(not('A'<=c<='Z' or '0'<=c<='9') for c in text):nonalnum.append({'id':id,'text':text})
  resolved=requested_mode(r)
  if target!=resolved:
   modes.append({'id':id,'split':split,'requested_colors':r.get('requested_colors'),'requested_modes':r.get('requested_modes'),'resolved_requested_mode':resolved,'human_target_color':target,'text':text,'human_answer':ans,'answer_for_requested_mode':answer_for(text,cs,resolved),'answer_differs':ans!=answer_for(text,cs,resolved)})
  vs=versions[id];fields=('text','colors','target_color','answer','status')
  changed=[]
  for (n0,a),(n1,b) in zip(vs,vs[1:]):
   fs=[k for k in fields if a.get(k)!=b.get(k)]
   if fs:changed.append({'from_line':n0,'to_line':n1,'fields':fs})
  if changed:history_changes.append({'id':id,'split':split,'versions':len(vs),'changes':changed})
 distributions[split]={'reviewed':len(rows),'characters':dict(chars.most_common()),'per_character_color':dict(colors),'target_color':dict(targets),'lengths':dict(sorted(lengths.items())),'answer_lengths':dict(sorted(alens.items())),'unicode_categories':dict(categories),'character_color_joint':dict(joint),'empty_answer_ids':empty,'lowercase':lower,'non_ASCII_upper_digit':nonalnum}
# Only image bytes/pixels + split/ID accessed for test.
images={}; encoded=defaultdict(list); pixels=defaultdict(list); phashes={}; image_issues=[]; sizes=Counter()
for r in manifest:
 p=DATA/r['image'];id=r['id']
 if not p.is_file():image_issues.append({'id':id,'error':'missing_image'});continue
 digest=sha(p);encoded[digest].append(id)
 if digest!=id:image_issues.append({'id':id,'error':'file_sha256_not_id','actual_sha256':digest})
 with Image.open(p) as im:
  rgb=np.array(im.convert('RGB'));sizes.update([str(im.size)])
 pixels[hashlib.sha256(rgb.tobytes()).hexdigest()].append(id);images[id]=rgb
 small=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
 dct=cv2.dct(small)[:8,:8];bits=dct>np.median(dct.flatten()[1:]);bits[0,0]=False
 phashes[id]=int.from_bytes(np.packbits(bits.flatten()).tobytes(),'big')
def groups(dic):return [[{'id':i,'split':by_id[i]['split']} for i in ids] for ids in dic.values() if len(ids)>1]
near=[]; ids=list(phashes)
for aidx,a in enumerate(ids):
 for b in ids[aidx+1:]:
  if by_id[a]['split']==by_id[b]['split']:continue
  dist=(phashes[a]^phashes[b]).bit_count()
  if dist<=4:
   aa=images[a];bb=images[b]
   if aa.shape!=bb.shape:continue
   diff=np.abs(aa.astype(np.int16)-bb.astype(np.int16));fg=(aa.min(2)<220)|(bb.min(2)<220)
   near.append({'a':a,'a_split':by_id[a]['split'],'b':b,'b_split':by_id[b]['split'],'phash_hamming':dist,'rgb_mae':float(diff.mean()),'foreground_rgb_mae':float(diff[fg].mean()) if fg.any() else 0.,'fraction_pixels_different':float(np.any(diff>0,2).mean())})
# Text duplicates only TRAIN/VAL, never test labels.
text_groups=defaultdict(list)
for i,d in latest.items():
 if d.get('status')=='reviewed':text_groups[d['text']].append(i)
label_duplicates=[{'text':t,'samples':[{'id':i,'split':by_id[i]['split'],'colors':latest[i]['colors']} for i in ids]} for t,ids in text_groups.items() if len(ids)>1]
length_extremes=[]
for split in ('train','val'):
 lens=[len(d['text']) for i,d in latest.items() if by_id[i]['split']==split and d.get('status')=='reviewed']
 for i,d in latest.items():
  if by_id[i]['split']==split and d.get('status')=='reviewed' and (len(d['text'])==min(lens) or len(d['text'])==max(lens)):
   length_extremes.append({'id':i,'split':split,'length':len(d['text']),'text':d['text'],'colors':d['colors']})
tr=distributions['train']; va=distributions['val']
unseen={c:n for c,n in va['characters'].items() if c not in tr['characters']}
coverage={'val_characters_absent_from_train':unseen,
 'val_rows_with_unseen_characters':[{'id':i,'split':'val','text':d['text'],'unseen_characters':[c for c in d['text'] if c in unseen]} for i,d in latest.items() if by_id[i]['split']=='val' and d.get('status')=='reviewed' and any(c in unseen for c in d['text'])],
 'train_character_types':len(tr['characters']),'val_character_types':len(va['characters']),
 'train_singleton_character_types':sum(n==1 for n in tr['characters'].values()),'train_le2_character_types':sum(n<=2 for n in tr['characters'].values()),
 'empty_answer_records':[{'split':by_id[i]['split'],**latest[i]} for i in tr['empty_answer_ids']+va['empty_answer_ids']]}
(OUT/'coverage-and-empty-targets.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+'\n')
report={'scope':'Only train/val label text/colors/answer inspected. Test IDs/splits/status and image hashes/pixels only; no model run. Source labels/images unchanged.',
 'input_sha256':{n:sha(DATA/n) for n in ('manifest.json','inventory.json','annotations.jsonl')},'manifest_counts':dict(Counter(r['split'] for r in manifest)),
 'latest_status_by_split':{s:dict(Counter(latest_status.get(r['id'],'pending') for r in manifest if r['split']==s)) for s in ('train','val','test')},
 'history_lines':sum(1 for _ in (DATA/'annotations.jsonl').open()),'malformed_json':malformed,'unknown_ids':unknown,
 'validation_errors':issues,'mode_mismatch_summary':dict(Counter((m['split']+':'+str(m['human_target_color'])+'->'+m['resolved_requested_mode']) for m in modes)),
 'mode_mismatch_answer_differs':sum(x['answer_differs'] for x in modes),'distributions':distributions,'label_history_changed_samples':len(history_changes),
 'image_sizes':dict(sizes),'image_issues':image_issues,'exact_file_duplicate_groups':groups(encoded),'exact_pixel_duplicate_groups':groups(pixels),'cross_split_near_candidates':near,
 'near_method':'CPU 32x32 grayscale DCT 8x8 median pHash; DC bit zero; cross-split Hamming<=4. Candidates require human image check; never establish semantic duplicate on hash alone.',
 'train_val_text_duplicate_groups':label_duplicates}
for name,obj in [('audit-results.json',report),('target-mode-mismatches-train-val.json',modes),('history-changes-train-val.json',history_changes),('length-extremes-train-val.json',length_extremes)]:
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('manifest_counts','latest_status_by_split','history_lines','validation_errors','mode_mismatch_summary','mode_mismatch_answer_differs','label_history_changed_samples','image_sizes','image_issues','exact_file_duplicate_groups','exact_pixel_duplicate_groups','cross_split_near_candidates')},ensure_ascii=False,indent=2))
for s,d in distributions.items():print(s,{k:d[k] for k in ('reviewed','per_character_color','target_color','lengths','answer_lengths','unicode_categories','lowercase')},'non_ascii_count',len(d['non_ASCII_upper_digit']),'chars',len(d['characters']))
