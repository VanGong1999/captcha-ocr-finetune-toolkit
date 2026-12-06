"""Execute only after explicit GPU handoff: fixed plans, sequential export/calibration.
No candidate expansion. Reports accepted/nonempty/string metrics without replacing old files.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def business_metrics(truths,predictions,colors):
 from color_experiments_generic import score_answers
 report=score_answers(truths,predictions,colors)
 report.update(nonempty_exact=sum(bool(p['answer']) and p['answer']==t for t,p in zip(truths,predictions)),
               nonempty_accepted_exact=sum(bool(p['answer']) and p['answer']==t and p.get('status')!='needs_review' for t,p in zip(truths,predictions)),
               empty_prediction_count=sum(not p['answer'] for p in predictions),empty_truth_count=sum(not t for t in truths),
               needs_review_count=sum(p.get('status')=='needs_review' for p in predictions),primary_metric='nonempty_accepted_exact')
 for c in report['by_color']:
  ix=[i for i,color in enumerate(colors) if color==c]
  report['by_color'][c]['nonempty_accepted_exact']=sum(bool(predictions[i]['answer']) and predictions[i]['answer']==truths[i] and predictions[i].get('status')!='needs_review' for i in ix)
 return report


def summarize(directory,summary_out=None):
 import cv2
 from mps_predict import build_result
 directory=Path(directory);destination=directory if summary_out is None else Path(summary_out)
 if summary_out is not None:destination.mkdir(parents=True,exist_ok=False)
 full=json.loads((directory/'full.json').read_text());masked=json.loads((directory/'masked.json').read_text());config=json.loads((directory/'calibration/config.json').read_text());prov=json.loads((directory/'provenance.json').read_text())
 generic=json.loads((directory/'calibration/predictions.json').read_text());data=ROOT/'data/real-reviewed-20261201-v1'
 modes={'full_text':[],'original_hsv':[],'localized_only':[],'fusion':[]};fail=[];records=[]
 for f,m,g in zip(full,masked,generic):
  assert f['id']==m['id']==g['id'];image=cv2.imread(str(data/f['image']))
  raw=dict(answer=f['text'],status='suggested' if f['text'] else 'needs_review')
  hsv=dict(answer=m['text'],status='suggested' if m['text'] and m['mask_present'] else 'needs_review')
  local=build_result(image,f['target'],f,m,dict(localization=config['localization'],thresholds={c:2 for c in ['black','red','blue','yellow']}),{})
  fused=build_result(image,f['target'],f,m,config,{})
  assert fused['answer']==g['answer']
  for mode,pred in zip(modes,[raw,hsv,local,fused]):modes[mode].append(pred)
  record=dict(id=f['id'],image=f['image'],split=f['split'],truth=f['truth'],full_truth=f['full_truth'],**fused);records.append(record)
  if f['split']=='val' and not (fused['answer'] and fused['answer']==f['truth'] and fused['status']!='needs_review'):
   fail.append(record)
 metrics={}
 for split in ['train','val']:
  ix=[i for i,f in enumerate(full) if f['split']==split];metrics[split]={}
  for mode,preds in modes.items():
   truths=[full[i]['full_truth' if mode=='full_text' else 'truth'] for i in ix]
   metrics[split][mode]=business_metrics(truths,[preds[i] for i in ix],[full[i]['target'] for i in ix])
 report=dict(source_checkpoint=prov['source_checkpoint'],source_checkpoint_sha256=prov['source_checkpoint_sha256'],epoch=prov['source_best']['epoch'],config=config,metrics=metrics,
             scoring_policy='Primary: nonempty matching answer and CLI status!=needs_review. Also retain nonempty string exact, raw string exact, CER and empty counts.',
             test59_read=False,labels_changed=False,parameters_selected_on_train_only=True)
 (destination/'business-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));(destination/'cli-predictions.json').write_text(json.dumps(records,ensure_ascii=False,indent=2));(destination/'val-business-failures.json').write_text(json.dumps(fail,ensure_ascii=False,indent=2))
 return report


def prepare_jobs(new_run,plans,out,fullbest_name='warm-real-fullbest'):
 if Path(fullbest_name).name!=fullbest_name:raise ValueError('Unsafe fullbest directory name')
 jobs=[dict(name=fullbest_name,run=str(new_run))]
 for planpath in plans:
  plan=json.loads(Path(planpath).read_text())
  if not plan.get('frozen'):raise ValueError('Candidate plan is not frozen')
  for c in plan['candidates']:
   jobs.append(dict(name=c['model']+'-epoch'+str(c['epoch']),run=c['evaluation_view'],expected_sha=c['source_checkpoint_sha256']))
 if len(jobs)>6:raise ValueError('Fixed candidate budget exceeded')
 for job in jobs:
  job['out']=str(Path(out)/job['name'])
  best=json.loads((Path(job['run'])/'best.json').read_text())
  if job.get('expected_sha') and best.get('checkpoint_sha256')!=job['expected_sha']:raise ValueError('Frozen candidate view checkpoint changed')
 return jobs


def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--new-real-run',type=Path,required=True);a.add_argument('--plan',type=Path,action='append',required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--fullbest-name',default='warm-real-fullbest');a.add_argument('--mps-python',type=Path,required=True);a.add_argument('--cpu-python',type=Path,default=Path(sys.executable));a.add_argument('--execute',action='store_true');args=a.parse_args()
 jobs=prepare_jobs(args.new_real_run,args.plan,args.out,args.fullbest_name)
 if not args.execute:print(json.dumps(jobs,indent=2));return
 args.out.mkdir(parents=True,exist_ok=False);(args.out/'execution-plan.json').write_text(json.dumps(jobs,indent=2));rollup=[]
 for job in jobs:
  print('BEGIN',job['name'],flush=True)
  with (args.out/(job['name']+'-export.log')).open('x') as log:
   subprocess.run([str(args.mps_python),str(ROOT/'scripts/mps_export_predictions.py'),'--run',job['run'],'--out',job['out']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
  with (args.out/(job['name']+'-calibration.log')).open('x') as log:
   subprocess.run([str(args.cpu_python),str(ROOT/'scripts/color_experiments_generic.py'),'--full',str(Path(job['out'])/'full.json'),'--masked',str(Path(job['out'])/'masked.json'),'--calibrate','--out',str(Path(job['out'])/'calibration')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
  report=summarize(job['out']);rollup.append(dict(name=job['name'],directory=job['out'],**report));(args.out/'rollup.json').write_text(json.dumps(rollup,ensure_ascii=False,indent=2));print('DONE',job['name'],json.dumps(report['metrics']['val']['fusion']),flush=True)
 print('ALL GPU EXPORT PROCESSES EXITED; GPU RELEASED',flush=True)

if __name__=='__main__':main()
