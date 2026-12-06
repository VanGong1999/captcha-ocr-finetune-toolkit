"""CPU pixel heuristic; candidates only. Test labels/images excluded from color audit."""
from pathlib import Path
import json
import numpy as np
import cv2
from PIL import Image,ImageDraw
ROOT=Path.cwd();OUT=Path(__file__).resolve().parent;DATA=ROOT/'local-finetune/data/real-v1'
manifest={r['id']:r for r in json.loads((DATA/'manifest.json').read_text())};labels={}
for line in (DATA/'annotations.jsonl').read_text().splitlines():
 d=json.loads(line)
 if manifest[d['id']]['split'] in ('train','val'):labels[d['id']]=d
candidates=[]
for id,d in labels.items():
 if d.get('status')!='reviewed':continue
 a=np.array(Image.open(DATA/manifest[id]['image']).convert('RGB')).astype(int);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
 masks={'red':(r>160)&(g<90)&(b<90),'blue':(b>160)&(r<90)&(g<90),'yellow':(r>160)&(g>160)&(b<90)}
 for color,mask in masks.items():
  if color in d['colors']:continue
  n,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
  areas=sorted([int(s[cv2.CC_STAT_AREA]) for s in stats[1:] if s[cv2.CC_STAT_AREA]>=30],reverse=True)
  if sum(areas)>=100:
   candidates.append({'id':id,'split':manifest[id]['split'],'color_absent_from_labels':color,'colored_components_ge30_pixels':areas,'total_component_pixels':sum(areas),'text':d['text'],'colors':d['colors'],'target_color':d['target_color'],'answer':d['answer']})
(OUT/'pixel-color-candidates-train-val.json').write_text(json.dumps(candidates,ensure_ascii=False,indent=2)+'\n')
for j in range(0,len(candidates),20):
 rows=candidates[j:j+20];canvas=Image.new('RGB',(1000,120*((len(rows)+1)//2)),'white');draw=ImageDraw.Draw(canvas)
 for k,x in enumerate(rows):
  dx=(k%2)*500;dy=(k//2)*120;canvas.paste(Image.open(DATA/manifest[x['id']]['image']).resize((240,100)),(dx,dy+18));draw.text((dx,dy),f"{j+k} {x['split']} {x['id'][:8]} missing {x['color_absent_from_labels']} pix {x['total_component_pixels']}",fill='black');draw.text((dx+245,dy+25),x['text']+'\n'+','.join(x['colors'])+'\nmode:'+x['target_color']+' answer:'+x['answer'],fill='black')
 canvas.save(OUT/f'pixel-color-candidates-{j//20:02d}.png')
print('candidate count',len(candidates));print(json.dumps(candidates,ensure_ascii=False))
