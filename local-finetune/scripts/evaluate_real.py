"""Raw text and HSV target-answer evaluation on one frozen reviewed split."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from infer import load, predict
from evaluation_data import read_records
from real_metrics import summarize, uppercase_ascii


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--split',choices=['val','test','train'],default='val')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    rows=read_records(a.data,'reviewed',a.split)
    model,decoder=load(a.weights)
    paths=[a.data/r['image'] for r in rows]
    report=dict(split=a.split,weights=str(a.weights),weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                policy='ASCII letters uppercase; raw-case exact also retained; mask-missing is abstention, not a true empty answer')
    for mode,colors in [('full',None),('target',[r['target_color'] for r in rows])]:
        started=time.perf_counter();predictions=predict(model,decoder,paths,target_colors=colors)
        scored=[]
        for row,pred in zip(rows,predictions):
            scored.append(dict(id=row['id'],image=row['image'],truth=row['text'] if mode=='full' else row['answer'],
                raw_prediction=pred['text'],prediction=uppercase_ascii(pred['text']),status=pred['status'] if pred['text'] else 'needs_review',
                confidence=pred['confidence'],color=row['target_color']))
        with (a.output/f'{mode}-predictions.jsonl').open('w') as f:
            for record in scored:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        metric=summarize(scored)
        metric['by_color']={c:summarize([r for r in scored if r['color']==c]) for c in ['red','blue','yellow','black']}
        metric['seconds']=time.perf_counter()-started;report[mode]=metric
    (a.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
