"""Predeclared equal-weight V5 ensemble; original TRAIN fit and all111VAL score."""
import itertools
import json
from pathlib import Path
import sys
import time
import cv2

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'scripts'))
from certified_average import average
from full_data_evaluate import digest,load_development_cache,read_pack
from full_data_eval_core import prediction_from_cache,score_business
from full_data_postprocess import build_business_result,calibrate_business_train
from full_data_final import runtime_source_hashes,cache_source_hashes

ROOT=Path('/path/to/captcha-assets/full-data-goal-20261201/eval-cache')
CACHES=[ROOT/name for name in ['domain-balanced-e03-full-colorfix-v2','domain-balanced-average-e03-e04-full-colorfix-v2','domain-balanced-e05-full-colorfix-v2']]
BASE=HERE.parent/'eval-domain-balanced-average-e03-e04-greedy-colorfix-v2'

def write(name,data):
    with (HERE/name).open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2)

def main():
    started=time.perf_counter();sources=runtime_source_hashes();cache_sources=cache_source_hashes()
    loaded=[load_development_cache(path) for path in CACHES]
    master,prepared=loaded[0]
    for manifest,records in loaded:
        assert manifest['characters']==master['characters']
        assert manifest['preprocessing']==master['preprocessing']
        assert manifest['annotations_sha256']==master['annotations_sha256']
        assert manifest['frozen_manifest_sha256']==master['frozen_manifest_sha256']
        assert manifest['inference_sources_sha256']==cache_sources
        assert [row for _,row,_ in records]==[row for _,row,_ in prepared]
    plan=dict(source_caches=[str(p) for p in CACHES],cache_manifest_sha256=[digest(p/'manifest.json') for p in CACHES],
         weights=[1/3]*3,method='greedy only',train_calibration='same18 localization grid and confidence gate as baseline; all colored original TRAIN',
         full_rows=1299,train=1188,val=111,test=0,uncertified_policy='No metrics/promotion if ANY frame cannot be proven exactly from compact inputs',
         runtime_sources_sha256=sources,helper_sha256=digest(HERE/'certified_average.py'),driver_sha256=digest(Path(__file__)),
         no_model_inference=True,no_website_access=True,no_label_changes=True)
    write('predeclared-plan.json',plan)
    rows=[];images=[];full=[];masked=[];proofs=[];baseline=[];uncertified=[]
    base_metrics=json.loads((BASE/'metrics.json').read_text())
    for n,(_,row,image_path) in enumerate(prepared):
        image=cv2.imread(str(image_path));assert image is not None
        rowviews=[];baseviews=[]
        for view in ['full','masked']:
            infos=[records[n][0].get(view) for _,records in loaded]
            if infos[0] is None:
                assert all(x is None for x in infos);rowviews.append(None);baseviews.append(None);continue
            assert all(x is not None for x in infos)
            assert all(info['resized_width']==infos[0]['resized_width'] for info in infos)
            assert all(info.get('mask_present',True)==infos[0].get('mask_present',True) for info in infos)
            packs=[read_pack(path/info['path']) for path,info in zip(CACHES,infos)]
            combined,proof=average(packs)
            proof.update(id=row['id'],split=row['split'],view=view);proofs.append(proof)
            if not proof['certified']:uncertified.append(proof)
            kwargs=dict(method='greedy',original_width=prepared[n][0]['original_width'],resized_width=infos[0]['resized_width'],padded_width=master['padded_width'])
            prediction=prediction_from_cache(combined,master['characters'],**kwargs)
            prediction['mask_present']=infos[0].get('mask_present',True);rowviews.append(prediction)
            original=prediction_from_cache(packs[1],master['characters'],**kwargs)
            original['mask_present']=infos[1].get('mask_present',True);baseviews.append(original)
        rows.append(row);images.append(image);full.append(rowviews[0]);masked.append(rowviews[1])
        b=build_business_result(image,baseviews[0],baseviews[1],row['target_mode'],base_metrics['config'])
        baseline.append(dict(id=row['id'],split=row['split'],full_text=b['full_text'],full_colors=b['full_colors'],
            target_mode=b['target_mode'],answer=b['answer'],status=b['status'],selected_view=b['selected_view'],text_truth=row['text'],answer_truth=row['truth_answer']))
        if (n+1)%200==0:print('processed',n+1,flush=True)
    assert baseline==json.loads((BASE/'predictions.json').read_text())
    write('certification.json',dict(views=len(proofs),uncertified_views=len(uncertified),proofs=proofs))
    if uncertified:
        write('result.json',dict(status='inconclusive_compact_cache',uncertified_views=len(uncertified),
            baseline_reproduced=True,accuracy_reported=False,promoted=False,seconds=time.perf_counter()-started))
        print('Inconclusive compact cache:',len(uncertified),'views; no accuracy or promotion',flush=True);return
    train=[i for i,r in enumerate(rows) if r['split']=='train' and r['target_mode']!='all']
    grid=[dict(offset=o,radius=r,fraction=f,saturation=150) for o,r,f in itertools.product([-4,0,4],[6,9,12],[.15,.3])]
    fit=calibrate_business_train([images[i] for i in train],[rows[i]['target_mode'] for i in train],
        [full[i] for i in train],[masked[i] for i in train],[rows[i]['truth_answer'] for i in train],splits=['train']*len(train),localization_grid=grid)
    preds=[]
    for row,image,fp,mp in zip(rows,images,full,masked):
        r=build_business_result(image,fp,mp,row['target_mode'],fit['config'])
        preds.append(dict(id=row['id'],split=row['split'],full_text=r['full_text'],full_colors=r['full_colors'],target_mode=r['target_mode'],
            answer=r['answer'],status=r['status'],selected_view=r['selected_view'],text_truth=row['text'],answer_truth=row['truth_answer']))
    result=dict(status='certified_development_control',config=fit['config'],baseline_reproduced=True,all_views_certified=True,
         promoted=False,production_runtime_implemented=False,test_evaluated=False,seconds=time.perf_counter()-started)
    for split in ['train','val']:
        ix=[i for i,r in enumerate(rows) if r['split']==split]
        result[split]=score_business([rows[i] for i in ix],[preds[i] for i in ix])
    assert result['train']['n']==1188 and result['val']['n']==111
    assert runtime_source_hashes()==sources and cache_source_hashes()==cache_sources
    assert [digest(p/'manifest.json') for p in CACHES]==plan['cache_manifest_sha256']
    write('calibration.json',fit);write('predictions.json',preds);write('result.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
