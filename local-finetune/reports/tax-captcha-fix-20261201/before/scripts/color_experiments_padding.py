"""Padded raw-image views: test sampling phase without modifying source files."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from color_experiments_v1 import run,load,metrics
from color_experiments_localize import colorize
from color_experiments_selected import LOCALIZATION
from evaluation_data import read_records

def main():
 a=argparse.ArgumentParser();a.add_argument('--weights',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 data=Path('data/real-reviewed-20261201-v1');train=read_records(data,'reviewed','train');val=read_records(data,'reviewed','val');rows=train+val;images=[cv2.imread(str(data/r['image'])) for r in rows];cols=[r['target_color'] for r in rows];model,dec=load(args.weights);report={}
 for pad in [2,4,6]:
  padded=[cv2.copyMakeBorder(im,0,0,pad,pad,cv2.BORDER_CONSTANT,value=(255,255,255)) for im in images];ps=run(model,dec,padded,cols,'raw')
  for r,p,im in zip(rows,ps,images):
   for span in p['spans']:span['center_x']-=pad
   cs=colorize(im,p['spans'],**LOCALIZATION);selected=[s for s,c in zip(p['spans'],cs) if c==r['target_color']];p.update(id=r['id'],truth=r['answer'],split=r['split'],target=r['target_color'],answer=''.join(s['text'] for s in selected),colors=cs,target_confidence=float(np.mean([s['confidence'] for s in selected])) if selected else p['confidence'])
  (args.out/f'pad{pad}.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));report[str(pad)]={'train':metrics(train,[p['answer'] for p in ps[:len(train)]]),'val':metrics(val,[p['answer'] for p in ps[len(train):]])};(args.out/'metrics.json').write_text(json.dumps(report,indent=2));print(pad,json.dumps(report[str(pad)]),flush=True)
if __name__=='__main__':main()
