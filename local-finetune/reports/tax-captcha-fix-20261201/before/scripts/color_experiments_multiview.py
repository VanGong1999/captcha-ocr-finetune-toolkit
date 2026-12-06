"""Select multiview rule per color using TRAIN only, record every rule."""
import argparse,json,math
from pathlib import Path
from collections import Counter
from rapidfuzz.distance import Levenshtein

def choose(candidates,rule):
 if rule=='confidence':return max(candidates,key=lambda p:p[1])[0]
 if rule=='vote':
  ct=Counter(t for t,c in candidates);return max(candidates,key=lambda p:(ct[p[0]],p[1]))[0]
 alpha=float(rule.split(':')[1]);weights=[math.exp(alpha*c) for t,c in candidates]
 return min(candidates,key=lambda p:(sum(w*Levenshtein.distance(p[0],t) for (t,c),w in zip(candidates,weights)),-p[1]))[0]

def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);args=a.parse_args();out=args.root/'multiview';out.mkdir(exist_ok=False)
 raw=json.loads((args.root/'run2-fulltrain/raw.json').read_text());loc=json.loads((args.root/'localize-full/predictions.json').read_text());base=json.loads((args.root/'run2-fulltrain/baseline.json').read_text());pads=[json.loads((args.root/f'padding/pad{p}.json').read_text()) for p in [2,4,6]]
 rows=[]
 for i,(r,l,b) in enumerate(zip(raw,loc,base)):
  selected=[s for s,c in zip(r['spans'],l['colors']) if c==r['target']];conf=sum(s['confidence'] for s in selected)/len(selected) if selected else r['confidence']
  candidates=[(l['text'],conf)]+[(p[i]['answer'],p[i]['target_confidence']) for p in pads]
  rows.append(dict(id=r['id'],truth=r['truth'],split=r['split'],target=r['target'],candidates=candidates,baseline=(b['text'],b['confidence'])))
 trials=[];selected={}
 for color in ['black','red','blue','yellow']:
  tr=[r for r in rows if r['split']=='train' and r['target']==color];ts=[]
  for include in [False,True]:
   for rule in ['confidence','vote','medoid:0','medoid:2','medoid:5','medoid:10']:
    answers=[choose(r['candidates']+([r['baseline']] if include else []),rule) for r in tr]
    ts.append(dict(color=color,include_mask=include,rule=rule,train_exact=sum(r['truth']==p for r,p in zip(tr,answers)),train_edits=sum(Levenshtein.distance(r['truth'],p) for r,p in zip(tr,answers))))
  ts.sort(key=lambda t:(-t['train_exact'],t['train_edits']));selected[color]=ts[0];trials+=ts
 ps=[]
 for r in rows:
  cfg=selected[r['target']];answer=choose(r['candidates']+([r['baseline']] if cfg['include_mask'] else []),cfg['rule']);ps.append(dict(**r,answer=answer))
 report=dict(selected=selected,selection_split='train only',test_scored=False)
 for split in ['train','val']:
  rr=[r for r in ps if r['split']==split];report[split]=dict(n=len(rr),exact=sum(r['truth']==r['answer'] for r in rr),cer=sum(Levenshtein.distance(r['truth'],r['answer']) for r in rr)/sum(len(r['truth']) for r in rr))
 for name,obj in [('metrics',report),('predictions',ps),('trials',trials)]: (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
