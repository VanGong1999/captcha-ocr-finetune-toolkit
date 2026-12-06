"""Freeze at most three additional business-answer candidates from train-run JSON.
CPU/read-only model selection: never imports models, images or test59 records.
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def freeze_plan(run_paths,out,max_extra=3):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);views=out/'evaluation-views';views.mkdir()
    source_info=[];chosen=[];selections=[]
    for model,run in run_paths:
        run=Path(run)
        if (run/'exit-code.txt').read_text().strip()!='0':raise ValueError('Only completed source training runs are selectable')
        published=json.loads((run/'best.json').read_text());config=json.loads((run/'config.json').read_text());epochs=[]
        for path in sorted(run.glob('epoch-*-metrics.json')):
            metric=json.loads(path.read_text())
            if not {'full','target','epoch'}<=metric.keys():raise ValueError('Incomplete epoch metric: '+str(path))
            if metric['full']['samples']!=22 or metric['target']['samples']!=22:raise ValueError('Candidate metrics must use the same val22 development set')
            epochs.append((metric,path))
        baseline_present=all((run/name).is_file() for name in ['epoch-000.pt','baseline-metrics.json','baseline-target-metrics.json'])
        if baseline_present:
            baseline=dict(epoch=0,full=json.loads((run/'baseline-metrics.json').read_text()),target=json.loads((run/'baseline-target-metrics.json').read_text()))
            if baseline['full']['samples']!=22 or baseline['target']['samples']!=22:raise ValueError('Baseline must use val22')
            epochs.append((baseline,run/'baseline-metrics.json'))
        if not epochs:raise ValueError('No completed epoch metrics')
        rules=[('hsv_best','max val.target.accepted_exact, then min val.target.cer, then earliest epoch',
                min(epochs,key=lambda pair:(-pair[0]['target']['accepted_exact'],pair[0]['target']['cer'],pair[0]['epoch']))),
               ('full_cer_min','min val.full.cer, then max val.full.accepted_exact, then earliest epoch',
                min(epochs,key=lambda pair:(pair[0]['full']['cer'],-pair[0]['full']['accepted_exact'],pair[0]['epoch'])))]
        by_epoch={}
        for rule,criterion,(metric,path) in rules:
            epoch=metric['epoch'];duplicate=(epoch==published['epoch'] or epoch in by_epoch)
            selections.append(dict(model=model,rule=rule,criterion=criterion,selected_epoch=epoch,
                                   deduplicated=duplicate,dedup_reason=('already evaluated published full-best' if epoch==published['epoch'] else 'same as other rule' if epoch in by_epoch else None)))
            if epoch==published['epoch']:continue
            if epoch in by_epoch:
                by_epoch[epoch]['selected_by'].append(rule);continue
            checkpoint=run/f'epoch-{epoch:03d}.pt';digest=sha(checkpoint)
            if checkpoint.with_suffix('.pt.sha256').read_text().split()[0]!=digest:raise ValueError('Source checkpoint SHA mismatch')
            view=views/f'{model}-{rule}-epoch{epoch:03d}';view.mkdir()
            best=dict(epoch=epoch,checkpoint=str(checkpoint),checkpoint_sha256=digest,selection_split='val',metrics=metric)
            (view/'best.json').write_text(json.dumps(best,indent=2))
            for name in ['config.json','exit-code.txt']:(view/name).write_bytes((run/name).read_bytes())
            for suffix in ['validation','target-validation']:
                name=f'{"baseline" if epoch==0 else f"epoch-{epoch:03d}"}-{suffix}.jsonl'
                if (run/name).is_file():(view/name).write_bytes((run/name).read_bytes())
            metadata=dict(kind='evaluation_view',new_training=False,source_run=str(run),source_published_full_best=published,
                          candidate_rule=rule,source_checkpoint=str(checkpoint),source_checkpoint_sha256=digest,
                          source_config_sha256=sha(run/'config.json'),gpu_export_authorized=False,
                          note='Read-only evaluation view pointing at retained original checkpoint; source best.json not changed')
            (view/'evaluation-view.json').write_text(json.dumps(metadata,indent=2))
            candidate=dict(model=model,selected_by=[rule],epoch=epoch,source_run=str(run),source_checkpoint=str(checkpoint),
                           source_checkpoint_sha256=digest,source_metrics_json=str(path),source_metrics_sha256=sha(path),
                           evaluation_view=str(view.resolve()),full_validation=metric['full'],original_hsv_validation=metric['target'],
                           source_epoch_metrics=metric,already_exported=False,subsequent_color_selection='Recalibrate localization and confidence gate on train247 only, then report val22 once')
            by_epoch[epoch]=candidate;chosen.append(candidate)
        source_info.append(dict(model=model,run=str(run),completed_epoch_metrics=len(epochs),published_full_best_epoch=published['epoch'],
                                published_full_best_json_sha256=sha(run/'best.json'),source_config=config,
                                epoch_metric_inputs=[dict(epoch=m['epoch'],path=str(p),sha256=sha(p)) for m,p in epochs],
                                baseline_included=baseline_present,
                                baseline_target_metrics_sha256=sha(run/'baseline-target-metrics.json') if baseline_present else None,
                                baseline_excluded=None if baseline_present else 'No retained epoch-000.pt plus original HSV baseline metric; do not invent a candidate'))
    if len(chosen)>max_extra:raise ValueError('Unique extra candidate fixed budget exceeded; do not expand search')
    plan=dict(plan_version=1,frozen=True,selection_data='existing real val22 training-run JSON only; no inference performed',
              rules_evaluated=2*len(run_paths),unique_extra_candidates=len(chosen),maximum_extra_candidates=max_extra,
              metrics_epochs_read=sum(x['completed_epoch_metrics'] for x in source_info),
              sources=source_info,selections=selections,candidates=chosen,
              constraints=['No GPU execution until root explicitly signals GPU idle','No further val-driven candidate expansion in this phase',
                           'Recalibrate each candidate using train only; keep every result','Use unchanged frozen labels until user explicitly confirms corrections',
                           'Lock all candidate/model/color plans before one final historical59 reference evaluation'],
              test59_images_or_labels_or_metrics_read=False,source_best_modified=False,new_training=False,gpu_used=False,
              warning='These are additional development-set selections over retained completed checkpoints, plus prior full-best selection; not the total project comparisons. val22 has black11,blue9,red2,yellow0 and has been reused extensively. Scores are exploratory and cannot establish independent generalization.')
    (out/'candidate-plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));print(json.dumps(dict(candidates=[dict(model=c['model'],epoch=c['epoch'],selected_by=c['selected_by'],sha256=c['source_checkpoint_sha256']) for c in chosen],selections=selections),indent=2))
    return plan


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);args=a.parse_args();base=Path('/path/to/captcha-assets/accuracy-goal/runs');freeze_plan([('mobile',base/'mps-ctc-lr1e4-v1'),('server',base/'mps-server-ctc-lr1e4-v1')],args.out)
if __name__=='__main__':main()
