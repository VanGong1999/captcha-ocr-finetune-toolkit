"""TRAIN-only control: omit the three previously disputed TRAIN color labels.

No labels are corrected; all TRAIN/VAL rows remain in scoring. The exclusion IDs
were already used by masked training, before this experiment. No TEST is read.
"""
import itertools
import json
from pathlib import Path
import sys
import time

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from full_data_evaluate import digest, load_development_cache, read_pack
from full_data_eval_core import prediction_from_cache, score_business
from full_data_postprocess import build_business_result, calibrate_business_train
from full_data_final import runtime_source_hashes

CACHE = Path('/path/to/captcha-assets/full-data-goal-20261201/eval-cache/domain-balanced-average-e03-e04-full-colorfix-v2')
BASELINE = HERE / 'eval-domain-balanced-average-e03-e04-greedy-colorfix-v2'
DISPUTES = HERE / 'corrections/pending-four-color-proposals-rebased-colorfix-v2.json'
OUT = HERE / 'train-calibration-exclusion-v1'

def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def main():
    start = time.perf_counter()
    sources = runtime_source_hashes()
    manifest, prepared = load_development_cache(CACHE)
    dispute = json.loads(DISPUTES.read_text())
    assert dispute['source_annotations_sha256'] == manifest['annotations_sha256']
    excluded = {x['id'] for x in dispute['proposals'] if x['split'] == 'train'}
    assert len(excluded) == 3
    assert all(row['split'] == 'train' for _, row, _ in prepared if row['id'] in excluded)
    assert len([1 for _, row, _ in prepared if row['id'] in excluded]) == 3
    OUT.mkdir(exist_ok=False)
    plan = dict(hypothesis='Disputed TRAIN color labels can distort color localization/gate fitting.',
                excluded_ids=sorted(excluded), exclusion_scope='TRAIN calibration only; never excluded from metrics',
                disputed_labels_applied=False, source_disputes_sha256=digest(DISPUTES),
                cache_manifest_sha256=digest(CACHE / 'manifest.json'), runtime_sources_sha256=sources,
                script_sha256=digest(Path(__file__)), method='greedy', beam_width=8, top_k=16,
                no_test_access=True, no_new_model_inference=True)
    write('predeclared-plan.json', plan)
    rows=[]; images=[]; full=[]; masked=[]
    for i, (entry, row, path) in enumerate(prepared):
        image = cv2.imread(str(path)); assert image is not None
        decoded=[]
        for view in ('full','masked'):
            info = entry.get(view)
            if info is None:
                decoded.append(None); continue
            value = prediction_from_cache(read_pack(CACHE / info['path']), manifest['characters'],
                method='greedy', original_width=entry['original_width'], resized_width=info['resized_width'],
                padded_width=manifest['padded_width'], beam_width=8, top_k=16)
            value['mask_present'] = info.get('mask_present', True)
            decoded.append(value)
        rows.append(row); images.append(image); full.append(decoded[0]); masked.append(decoded[1])
        if (i+1)%300 == 0: print('decoded',i+1,flush=True)
    def predict(config):
        predictions=[]
        for row, image, fp, mp in zip(rows,images,full,masked):
            result=build_business_result(image,fp,mp,row['target_mode'],config)
            predictions.append(dict(id=row['id'], split=row['split'], full_text=result['full_text'],
                full_colors=result['full_colors'], target_mode=result['target_mode'], answer=result['answer'],
                status=result['status'], selected_view=result['selected_view'],
                text_truth=row['text'], answer_truth=row['truth_answer']))
        return predictions
    baseline_metrics=json.loads((BASELINE/'metrics.json').read_text())
    baseline=predict(baseline_metrics['config'])
    assert baseline == json.loads((BASELINE/'predictions.json').read_text()), 'Baseline not reproduced exactly'
    train=[i for i,row in enumerate(rows) if row['split']=='train' and row['target_mode']!='all' and row['id'] not in excluded]
    grid=[dict(offset=o,radius=r,fraction=f,saturation=150) for o,r,f in itertools.product([-4,0,4],[6,9,12],[.15,.3])]
    fit=calibrate_business_train([images[i] for i in train],[rows[i]['target_mode'] for i in train],
        [full[i] for i in train],[masked[i] for i in train],[rows[i]['truth_answer'] for i in train],
        splits=['train']*len(train),localization_grid=grid)
    preds=predict(fit['config'])
    metrics=dict(method='greedy',beam_width=8,top_k=16,config=fit['config'],
        calibration_split='train only; three predeclared disputed TRAIN labels omitted from fitting',
        cache=str(CACHE),cache_manifest_sha256=digest(CACHE/'manifest.json'),override_sha256=None,
        test_evaluated=False,all_rows_included=True,runtime_sources_sha256=sources,
        plan_sha256=digest(OUT/'predeclared-plan.json'),calibration_train_n=len(train))
    for split in ('train','val'):
        ix=[i for i,row in enumerate(rows) if row['split']==split]
        metrics[split]=score_business([rows[i] for i in ix],[preds[i] for i in ix])
        assert score_business([rows[i] for i in ix],[baseline[i] for i in ix]) == baseline_metrics[split]
    assert len([r for r in rows if r['split']=='train']) == 1188
    assert len([r for r in rows if r['split']=='val']) == 111
    assert runtime_source_hashes() == sources
    assert digest(DISPUTES) == plan['source_disputes_sha256']
    assert digest(CACHE/'manifest.json') == plan['cache_manifest_sha256']
    metrics['seconds']=time.perf_counter()-start
    write('calibration.json',fit);write('metrics.json',metrics);write('predictions.json',preds)
    write('comparison.json',dict(baseline_reproduced_all_predictions=True,baseline_val=baseline_metrics['val'],
         candidate_val=metrics['val'],baseline_config=baseline_metrics['config'],candidate_config=fit['config'],
         all_1299_scored=True,labels_unchanged=True,no_test_read=True,
         val_changes=[dict(id=a['id'],before=a['answer'],after=b['answer'],truth=a['answer_truth'])
                      for a,b in zip(baseline,preds) if a['split']=='val' and a['answer']!=b['answer']]))
    print(json.dumps(dict(val=metrics['val'],config=fit['config'],seconds=metrics['seconds']),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
