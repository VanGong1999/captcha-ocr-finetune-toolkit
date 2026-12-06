"""Train-only localization calibration over saved model predictions, no test reads."""
import json,argparse,itertools
from pathlib import Path
import cv2,numpy as np
from rapidfuzz.distance import Levenshtein

def colorize(image,spans,offset=0,radius=12,fraction=.12,saturation=150,minimum=6):
 h,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
 masks=[((h<=12)|(h>=165))&(s>=saturation)&(v>=55),(h>=90)&(h<=135)&(s>=saturation)&(v>=55),(h>=15)&(h<=40)&(s>=saturation)&(v>=70),v<=105]
 # Match original component cleanup, but parameterize geometry separately.
 for i,m in enumerate(masks):
  n,c,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'),8);keep=np.zeros(n,bool);keep[1:]=stats[1:,4]>=4;masks[i]=keep[c]
 result=[]
 for i,sp in enumerate(spans):
  center=sp['center_x']+offset
  left=max(center-radius,0 if not i else (spans[i-1]['center_x']+sp['center_x'])/2+offset)
  right=min(center+radius,image.shape[1] if i+1==len(spans) else (spans[i+1]['center_x']+sp['center_x'])/2+offset)
  x0,x1=max(0,int(left)),min(image.shape[1],max(int(left)+1,int(right)+1))
  counts=[int(m[3:-3,x0:x1].sum()) for m in masks];best=int(np.argmax(counts[:3]));choice=best if counts[best]>=minimum and counts[best]>=fraction*max(sum(counts),1) else 3
  result.append(['red','blue','yellow','black'][choice])
 return result

def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 raw=json.loads((args.run/'raw.json').read_text());data=Path('data/real-reviewed-20261201-v1');manifest=json.loads((data/'frozen-manifest.json').read_text());paths={r['id']:data/r['image'] for r in manifest if r['split'] in ['train','val']};images=[cv2.imread(str(paths[r['id']])) for r in raw]
 train=[i for i,r in enumerate(raw) if r['split']=='train'];val=[i for i,r in enumerate(raw) if r['split']=='val'];trials=[]
 for off,rad,frac,sat in itertools.product([-4,0,4,8],[6,9,12,16],[.08,.12,.2,.3],[120,150]):
  cfg=dict(offset=off,radius=rad,fraction=frac,saturation=sat)
  answers=[''.join(s['text'] for s,c in zip(raw[i]['spans'],colorize(images[i],raw[i]['spans'],**cfg)) if c==raw[i]['target']) for i in train]
  exact=sum(raw[i]['truth']==p for i,p in zip(train,answers));edit=sum(Levenshtein.distance(raw[i]['truth'],p) for i,p in zip(train,answers))
  trials.append(dict(config=cfg,train_exact=exact,train_edits=edit))
 trials.sort(key=lambda x:(-x['train_exact'],x['train_edits'],abs(x['config']['offset']),x['config']['radius']))
 selected=trials[0];cfg=selected['config'];pred=[]
 for r,im in zip(raw,images):
  cs=colorize(im,r['spans'],**cfg);pred.append(dict(id=r['id'],split=r['split'],target=r['target'],truth=r['truth'],colors=cs,text=''.join(s['text'] for s,c in zip(r['spans'],cs) if c==r['target'])))
 report=dict(selected=selected,search_trials=len(trials),selection_split='train only',train_n=len(train),val_n=len(val),val_exact=sum(p['truth']==p['text'] for p in pred if p['split']=='val'),test_accessed=False)
 for name,obj in [('trials',trials),('predictions',pred),('metrics',report)]: (args.out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
