"""Confidence-gated color OCR fusion, selected only using TRAIN exact/CER."""
import argparse,json
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--localized',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 raw=json.loads((args.run/'raw.json').read_text());loc=json.loads((args.localized/'predictions.json').read_text());base=json.loads((args.run/'baseline.json').read_text());allrows=[]
 for r,l,b in zip(raw,loc,base):
  assert r['id']==l['id']==b['id']
  selected=[s for s,c in zip(r['spans'],l['colors']) if c==r['target']]
  rc=float(np.mean([s['confidence'] for s in selected])) if selected else r['confidence']
  allrows.append(dict(**l,raw_conf=rc,baseline=b['text'],baseline_conf=b['confidence']))
 trials=[];choices={}
 for color in ['black','red','blue','yellow']:
  train=[r for r in allrows if r['split']=='train' and r['target']==color]
  ct=[]
  for threshold in [-2]+[round(x,2) for x in np.arange(-.5,.51,.025)]+[2]:
   answers=[r['baseline'] if r['baseline_conf']-r['raw_conf']>threshold else r['text'] for r in train]
   ct.append(dict(color=color,threshold=threshold,exact=sum(r['truth']==p for r,p in zip(train,answers)),edits=sum(Levenshtein.distance(r['truth'],p) for r,p in zip(train,answers))))
  ct.sort(key=lambda x:(-x['exact'],x['edits'],-x['threshold']));choices[color]=ct[0];trials.extend(ct)
 preds=[]
 for r in allrows:
  threshold=choices[r['target']]['threshold'];answer=r['baseline'] if r['baseline_conf']-r['raw_conf']>threshold else r['text'];preds.append(dict(**r,answer=answer))
 report=dict(choices=choices,selection_split='train only',test_accessed=False)
 for split in ['train','val']:
  rr=[r for r in preds if r['split']==split];report[split]=dict(n=len(rr),exact=sum(r['answer']==r['truth'] for r in rr),cer=sum(Levenshtein.distance(r['answer'],r['truth']) for r in rr)/sum(len(r['truth']) for r in rr))
 for name,obj in [('metrics',report),('predictions',preds),('trials',trials)]: (args.out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
