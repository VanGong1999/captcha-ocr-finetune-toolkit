"""One predeclared ALL-only foreground control; no runtime/source/label edits."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import cv2
import torch

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[2]
sys.path.insert(0,str(PROJECT/'scripts'))
from foreground import clean_foreground
from full_data_evaluate import load_development_cache,read_pack,digest
from full_data_eval_core import prediction_from_cache,score_business
from full_data_postprocess import build_business_result
from full_data_final import runtime_source_hashes
from mps_ocr import load_model,prepare_image
from mps_resume import verified_digest
from model_probability_adapter import normalize_model_probabilities
from ctc_compact_cache import pack_ctc

ROOT=Path('/path/to/captcha-assets/full-data-goal-20261201')
CACHE=ROOT/'eval-cache/domain-balanced-average-e03-e04-full-colorfix-v2'
BASE=PROJECT/'reports/full-data-goal-20261201/eval-domain-balanced-average-e03-e04-greedy-colorfix-v2'
CONFIG=BASE.parent/'pipeline-domain-balanced-average-e03-e04-greedy-colorfix-v2.json'
OUT=ROOT/'eval-cache/foreground-all-val-control-v1'

def write(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)

def main():
    started=time.perf_counter();sources=runtime_source_hashes();config=json.loads(CONFIG.read_text())
    model_path=ROOT/'models/hf-domain-balanced-e03-e04-average-v1'
    checkpoint=ROOT/'averaging-candidates/domain-balanced-e03-e04-average-v1/weights-only.pt'
    assert verified_digest(checkpoint)==config['checkpoint_sha256']
    write('predeclared-plan.json',dict(method='greedy; fixed parent TRAIN color config',
        rule='Whiten background outside darkV<=100 or existing red/blue/yellow masks; original foreground colors retained; no morphology',
        scope='ONLY question mode ALL uses transformed full image; all colored questions unchanged',
        parameter_fit=False,validation_denominator=111,foreground_expected_rows=58,
        source_model=str(model_path),checkpoint_sha256=digest(checkpoint),config_sha256=digest(CONFIG),
        helper_sha256=digest(HERE/'foreground.py'),driver_sha256=digest(Path(__file__)),
        runtime_sources_sha256=sources,device='cpu',no_test_images_or_labels_used=True,
        raw_cpu_control='Same CPU batches infer raw and cleaned images; raw ALL texts must reproduce frozen parent outputs before scores are reported'))
    manifest,prepared=load_development_cache(CACHE);prepared=[x for x in prepared if x[1]['split']=='val'];assert len(prepared)==111
    assert manifest['checkpoint_sha256']==digest(checkpoint)
    torch.set_num_threads(2);model,chars=load_model(model_path,'cpu')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert state['characters']==chars
    model.load_state_dict(state['model'],strict=True);del state;model.eval()
    OUT.mkdir(exist_ok=False);all_ix=[i for i,(_,r,_) in enumerate(prepared) if r['target_mode']=='all'];assert len(all_ix)==58
    transformed={};raw_cpu={};packs=[]
    for start in range(0,len(all_ix),8):
        ix=all_ix[start:start+8];jobs=[]
        for i in ix:
            entry,row,path=prepared[i];image=cv2.imread(str(path))
            assert image is not None and digest(path)==entry['image_sha256']
            for tag,view in [('raw',image),('foreground',clean_foreground(image))]:
                array,width=prepare_image(view,'bgr');jobs.append((i,tag,array,width))
        with torch.inference_mode():ps=model(torch.from_numpy(np.stack([j[2] for j in jobs]))).last_hidden_state.float().cpu().numpy()
        for prob,(i,tag,_,width) in zip(ps,jobs):
            entry,row,path=prepared[i];packed=pack_ctc(normalize_model_probabilities(prob),[range(len(chars))],top_k=16)
            filename=row['id']+'-'+tag+'.npz';np.savez_compressed(OUT/filename,**packed)
            prediction=prediction_from_cache(packed,chars,method='greedy',original_width=entry['original_width'],resized_width=width,padded_width=manifest['padded_width'])
            (raw_cpu if tag=='raw' else transformed)[i]=prediction
            packs.append(dict(id=row['id'],view=tag,file=filename,sha256=digest(OUT/filename),image_sha256=entry['image_sha256']))
        print('processed ALL',min(start+8,len(all_ix)),'/',len(all_ix),flush=True)
    baseline=[];candidate=[];rows=[];parity=[]
    for i,(entry,row,path) in enumerate(prepared):
        image=cv2.imread(str(path));decoded=[]
        for view in ['full','masked']:
            info=entry.get(view)
            if info is None:decoded.append(None);continue
            pred=prediction_from_cache(read_pack(CACHE/info['path']),chars,method='greedy',original_width=entry['original_width'],resized_width=info['resized_width'],padded_width=manifest['padded_width'])
            pred['mask_present']=info.get('mask_present',True);decoded.append(pred)
        raw,mask=decoded
        if i in raw_cpu:parity.append(raw_cpu[i]['text']==raw['text'])
        for full,destination in [(raw,baseline),(transformed.get(i,raw),candidate)]:
            result=build_business_result(image,full,mask,row['target_mode'],config['color'])
            destination.append(dict(id=row['id'],split='val',full_text=result['full_text'],full_colors=result['full_colors'],target_mode=result['target_mode'],answer=result['answer'],status=result['status'],selected_view=result['selected_view'],text_truth=row['text'],answer_truth=row['truth_answer']))
        rows.append(row);assert digest(path)==entry['image_sha256']
    expected=[x for x in json.loads((BASE/'predictions.json').read_text()) if x['split']=='val'];assert baseline==expected
    assert runtime_source_hashes()==sources
    result=dict(baseline=score_business(rows,baseline),same_cpu_raw_text_parity=sum(parity),raw_parity_total=len(parity),
        candidate=score_business(rows,candidate) if all(parity) else None,
        prototype_only=True,production_runtime_implemented=False,promoted=False,no_gt_or_original_image_edits=True,
        seconds=time.perf_counter()-started,probabilities=str(OUT),test_evaluated=False)
    write('result.json',result);write('predictions.json',candidate)
    write('paired-answer-changes.json',[dict(id=a['id'],before=a['answer'],after=b['answer'],truth=a['answer_truth']) for a,b in zip(baseline,candidate) if a['answer']!=b['answer']])
    with (OUT/'manifest.json').open('x') as f:json.dump(dict(role='VAL-only diagnostic, not complete1299 selection cache',records=packs,source_cache=str(CACHE),source_manifest_sha256=digest(CACHE/'manifest.json'),runtime_sources_sha256=sources),f,indent=2)
    (OUT/'exit-code.txt').write_text('0\n');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
