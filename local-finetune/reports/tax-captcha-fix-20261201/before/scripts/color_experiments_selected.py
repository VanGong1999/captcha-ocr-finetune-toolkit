"""Selected experimental API: full OCR localized colors + HSV confidence gate.
This is experimental; labels/proposals/services are never written.
"""
import argparse,json
from pathlib import Path
import numpy as np
from color_experiments_v1 import run,load,metrics
from color_experiments_localize import colorize
from evaluation_data import read_records
import cv2
LOCALIZATION=dict(offset=4,radius=6,fraction=.3,saturation=150)
THRESHOLDS=dict(black=2.,red=-.25,blue=-.27,yellow=-2.)

def predict_answers(model,decoder,images,target_colors,batch=8):
 """Return a candidate answer with view evidence, without changing input images.
 images: list of original uint8 BGR arrays; target_colors: parallel English names.
 Reuses caller's Paddle model/decoder. No labels are accepted by this function.
 """
 full=run(model,decoder,images,target_colors,'raw',batch)
 masked=run(model,decoder,images,target_colors,'baseline',batch)
 result=[]
 for im,color,raw,base in zip(images,target_colors,full,masked):
  cs=colorize(im,raw['spans'],**LOCALIZATION)
  selected=[s for s,c in zip(raw['spans'],cs) if c==color]
  answer=''.join(s['text'] for s in selected)
  confidence=float(np.mean([s['confidence'] for s in selected])) if selected else raw['confidence']
  use_mask=base['confidence']-confidence>THRESHOLDS[color]
  result.append(dict(answer=base['text'] if use_mask else answer,view='baseline' if use_mask else 'localized_full',full_text=raw['text'],full_colors=cs,localized_answer=answer,localized_confidence=confidence,masked_answer=base['text'],masked_confidence=base['confidence'],status='experimental_suggestion'))
 return result

def main():
 a=argparse.ArgumentParser();a.add_argument('--weights',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--split',choices=['train','val'],default='val');args=a.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 data=Path('data/real-reviewed-20261201-v1');rows=read_records(data,'reviewed',args.split);images=[cv2.imread(str(data/r['image'])) for r in rows];model,dec=load(args.weights);ps=predict_answers(model,dec,images,[r['target_color'] for r in rows])
 (args.out/'predictions.json').write_text(json.dumps([dict(id=r['id'],truth=r['answer'],target=r['target_color'],**p) for r,p in zip(rows,ps)],ensure_ascii=False,indent=2));report=metrics(rows,[p['answer'] for p in ps]);(args.out/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
