"""Immutable train/val color decoding experiment; never loads test images."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,time,hashlib
from pathlib import Path
import cv2,numpy as np
from infer import load,RecResizeImg,paddle
from evaluation_data import read_records
from proposals import ctc_spans,suggest_colors
from colors import filter_color
from rapidfuzz.distance import Levenshtein

def masks(im,saturation=150):
 h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
 return {'red':((h<=12)|(h>=165))&(s>=saturation)&(v>=45),'blue':(h>=90)&(h<=135)&(s>=saturation)&(v>=45),'yellow':(h>=15)&(h<=40)&(s>=saturation)&(v>=60),'black':(v<=100)&(s<=110)}

def view(im,color,method):
 if method=='raw':return im
 if method=='baseline':return filter_color(im,color)[0]
 m=masks(im); chrom=m['red']|m['blue']|m['yellow']
 if method=='foreground':mask=m['black']|chrom
 elif method=='dark':mask=m['black']
 else:
  mask=m[color]
  if method=='outline_excluded' and color=='black':mask=mask & ~cv2.dilate(chrom.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
  if method=='dilated':mask=cv2.dilate(mask.astype('uint8'),np.ones((2,2),np.uint8)).astype(bool)
 return np.repeat(np.where(mask,0,255).astype('uint8')[:,:,None],3,axis=2)

def run(model,decoder,images,colors,method,batch=8):
 resize=RecResizeImg(image_shape=[3,48,320]);result=[]
 for st in range(0,len(images),batch):
  ims=[view(im,c,method) for im,c in zip(images[st:st+batch],colors[st:st+batch])]
  rs=[resize({'image':im}) for im in ims]
  with paddle.no_grad():out=model(paddle.to_tensor(np.stack([r['image'] for r in rs]),dtype='float32')).numpy()
  for original,im,r,p in zip(images[st:st+batch],ims,rs,out):
   spans=ctc_spans(p,decoder.character,im.shape[1],round(r['valid_ratio']*320))
   cs=suggest_colors(original,spans)
   result.append(dict(text=''.join(s['text'] for s in spans),spans=[{**s,**c} for s,c in zip(spans,cs)],confidence=float(np.mean([s['confidence'] for s in spans])) if spans else 0.))
 return result

def metrics(rows,preds):
 return dict(n=len(rows),exact=sum(r['answer']==p for r,p in zip(rows,preds)),cer=sum(Levenshtein.distance(r['answer'],p) for r,p in zip(rows,preds))/sum(len(r['answer']) for r in rows),by_color={c:dict(n=sum(r['target_color']==c for r in rows),exact=sum(r['target_color']==c and r['answer']==p for r,p in zip(rows,preds))) for c in ['black','red','blue','yellow']})

def main():
 a=argparse.ArgumentParser();a.add_argument('--weights',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--train-limit',type=int,default=48);args=a.parse_args()
 args.out.mkdir(parents=True,exist_ok=False);data=Path('data/real-reviewed-20261201-v1')
 train=read_records(data,'reviewed','train')[:args.train_limit];val=read_records(data,'reviewed','val');rows=train+val
 images=[cv2.imread(str(data/r['image'])) for r in rows];cols=[r['target_color'] for r in rows];model,dec=load(args.weights)
 methods=['raw','baseline','binary','dilated','outline_excluded','foreground','dark'];pred={};report={}
 for method in methods:
  start=time.time();pred[method]=run(model,dec,images,cols,method)
  (args.out/(method+'.json')).write_text(json.dumps([dict(id=r['id'],split=r['split'],truth=r['answer'],target=r['target_color'],**p) for r,p in zip(rows,pred[method])],ensure_ascii=False,indent=2))
  answers=[(''.join(s['text'] for s in p['spans'] if s['color']==c) if method in ['raw','foreground','dark'] else p['text']) for p,c in zip(pred[method],cols)]
  report[method]={split:metrics(rr,answers[sl]) for split,rr,sl in [('train',train,slice(0,len(train))),('val',val,slice(len(train),None))]};report[method]['seconds']=time.time()-start
  (args.out/'metrics.json').write_text(json.dumps(report,indent=2));print(method,json.dumps(report[method]),flush=True)
 (args.out/'provenance.json').write_text(json.dumps(dict(weights=str(args.weights),sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),train=len(train),val=len(val),test_accessed=False,selection='train and val only; small validation set and multiple comparisons; not independent generalization evidence'),indent=2))
if __name__=='__main__':main()
