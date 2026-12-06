from pathlib import Path
import json,sys,datetime
r=Path('/path/to/ocr-workspace/local-finetune');b=r/'reports/full-data-goal-20261201';o=b/'novice-report-20261202-v1';sys.path.insert(0,str(r/'scripts'))
from full_data_final import validate_selection
from asset_registry import register_asset
p=json.loads((o/'closure-evaluation-plan.json').read_text());metrics=json.loads((Path(p['evaluation'])/'metrics.json').read_text());previous=json.loads((b/'pipeline-v6-real-mask-e09-greedy-colorfix-v2.json').read_text())
previous.update(color=metrics['config'],checkpoint_sha256=p['sha256'],selection_status='Stopped-run closure only; equals102 business but full94 below retained96; not promoted; no TEST inference')
pipeline=b/'pipeline-v6-balanced-stopped-e01-greedy-colorfix-v2.json';pipeline.write_text(json.dumps(previous,ensure_ascii=False,indent=2))
v=dict(id='v6-balanced-stopped-e01-greedy-colorfix-v2',model=json.loads((b/'v6-balanced-replay-v1/plan.json').read_text())['model'],checkpoint=p['checkpoint'],pipeline_config=str(pipeline),validation_cache=str(Path(p['cache'])/'manifest.json'),validation_metrics=str(Path(p['evaluation'])/'metrics.json'))
validate_selection(v,r/'data/real-reviewed-20261201-full-colorfix-v2')
receipt=dict(status='validated_development_contract',variant=v,accepted_exact=metrics['val']['accepted_exact'],n=111,full_exact=metrics['val']['full_exact'],full_cer=metrics['val']['full_cer'],promoted=False,final_lock_created=False,test_evaluated=False,reason='Business tie102/111; retained average has higher full exact96vs94 and lowerCER. User asked stop further optimization until new data.')
(b/'selection-v6-balanced-stopped-e01-greedy-colorfix-v2.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
for directory,source in [(Path(p['cache']),'reports/full-data-goal-20261201/selection-v6-balanced-stopped-e01-greedy-colorfix-v2.json'),(Path('/path/to/captcha-assets/full-data-goal-20261201/eval-cache/foreground-all-val-control-v1'),'reports/full-data-goal-20261201/foreground-all-cpu-control-v1/result.json')]:
 a=register_asset(r,directory,'probe',source_report=source);print(a['archive_name'],len(a['files']))
now=datetime.datetime.now(datetime.timezone.utc).isoformat();hist=b/'status-history';hist.mkdir(exist_ok=True)
for n in ['status.json','next-experiments.json']:
 q=b/n;(hist/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-before-user-collection-first-'+n)).write_bytes(q.read_bytes())
s=json.loads((b/'status.json').read_text());s.update(phase='User requested collection first; model optimization stopped after2 completed epochs; detailed report in preparation',current_run=None,current_process_pid=None,current_exec_session=None,current_run_completed_epochs=2,current_run_epochs=8,current_run_completion='intentionally_interrupted_per_user',current_run_last_path=json.loads((b/'v6-balanced-replay-v1/plan.json').read_text())['run'],automatic_training_enabled=False,updated_utc=now)
s['collection_first_decision']={'utc':now,'source':'latest explicit user instruction','no_new_optimization':True,'night_collector_continues':True,'new_data_plan':'Official real images, human labels; future separately versioned70/10/20 train/val/test provisional split, with dedup and independent test annotation. Do not modify live assisted-test policy in place.','stop_receipt':str(o/'training-stop-verification.json'),'closure_result':receipt,'not_all_possible_methods_exhausted':True,'95_percent_goal_met':False,'deferred':['future training with new reviewed training partition','final winner model export and standalone parity','one locked172/3000 evaluation','updated final bilingual catalog and quiescent full backup']}
(b/'status.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
n=json.loads((b/'next-experiments.json').read_text());n.update(active_run=None,active_exec_session=None,active_process_pid=None,automatic_training_enabled=False,after_current_run={'status':'USER_COLLECTION_FIRST_HOLD','action':'Do not launch any more training/decoder/ensemble/threshold trials. Preserve all. Wait for explicit request after new data review and splitting.'},last_closure_business=102,last_closure_full=94,updated_utc=now)
(b/'next-experiments.json').write_text(json.dumps(n,ensure_ascii=False,indent=2))
with (b/'progress.txt').open('a') as f:f.write('\n'+now+' USER COLLECTION FIRST: stopped V6balanced after2 committed epochs; verified preserved0/1/2PT. One closure E1 full94 canonical102 ties best, no promotion. Retained V5avg full96/business102. No new training/parameter search; night collector and manual review continue. Detailed beginner report in preparation.\n')
print('Closure validated',receipt['accepted_exact'],receipt['full_exact'])
