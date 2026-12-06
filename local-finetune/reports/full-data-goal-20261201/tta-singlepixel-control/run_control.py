"""One predeclared CPU VAL-only TTA monitor. Never a validated runtime cache.

Mean probabilities at the same 40 time bins; no time realignment. Shifts act
after original BGR prepare_image, at resized/padded tensor coordinates. Labels
are used only for final paired scoring, never a transform or parameter choice.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
import sys
import hashlib
import json
import platform
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import cv2
import numpy as np
import torch
from colors import filter_color
from ctc_compact_cache import pack_ctc
from evaluation_data import read_records
from full_data_eval_core import canonical_record, prediction_from_cache, score_business
from full_data_final import RUNTIME_SOURCES
from full_data_postprocess import build_business_result
from model_probability_adapter import normalize_model_probabilities, PROBABILITY_POLICY
from mps_ocr import load_model, prepare_image
from tax_captcha import requested_mode

DATA = ROOT/'data/real-reviewed-20261201-full-colorfix-v2'
MODEL = Path('/path/to/captcha-assets/full-data-goal-20261201/models/hf-domain-balanced-e03-e04-average-v1')
REFERENCE = OUT.parent/'eval-domain-balanced-average-e03-e04-greedy-colorfix-v2/metrics.json'
EXPECTED_WEIGHT = 'e59e1401d5af1f33baafcb6f594b43075b72e3946fc9170c98ab527106837c3d'
SHIFTS = (-1, 0, 1)
SCHEMA = 'monitor-only-singlepixel-tta-v1-NOT-validated-inference-cache'

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')

def shift_zero(array, dx):
    result = np.zeros_like(array)
    if dx < 0:
        result[..., :dx] = array[..., -dx:]
    elif dx > 0:
        result[..., dx:] = array[..., :-dx]
    else:
        result[...] = array
    return result

def check_shift():
    a = np.arange(6, dtype=np.float32).reshape(1,1,6)+1
    assert shift_zero(a,-1).tolist() == [[[2,3,4,5,6,0]]]
    assert shift_zero(a,1).tolist() == [[[0,1,2,3,4,5]]]
    assert np.array_equal(shift_zero(a,0),a)
    assert not np.shares_memory(shift_zero(a,0),a)
    # Mapping is independent of dx: original/resized widths passed unchanged.
    mapping = lambda t: (t+.5)*320/40*120/240
    assert mapping(10) == 42
    return dict(zero_padding=True, nonwrapping=True, crop_opposite_edge=True,
                center_mapping_original_width=120, center_mapping_resized_width=240,
                unchanged_example_center_x=mapping(10))

def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    protected = [DATA/'frozen-manifest.json', DATA/'annotations-snapshot.jsonl', REFERENCE,
                 *[ROOT/'scripts'/n for n in RUNTIME_SOURCES],
                 *[p for p in MODEL.iterdir() if p.is_file()]]
    before = {str(p): sha(p) for p in protected}
    write('protected-hashes-before.json',before)
    assert before[str(MODEL/'model.safetensors')] == EXPECTED_WEIGHT
    reference = json.loads(REFERENCE.read_text())
    config = reference['config']
    rows = [canonical_record(r) for r in read_records(DATA,'reviewed','val')]
    assert len(rows)==111 and all(r['split']=='val' for r in rows)
    assert len(set(r['id'] for r in rows))==111
    # No read_records calls for train/test; only the specified VAL images open.
    images = []
    entries = []
    jobs = []
    for row in rows:
        path = DATA/row['image']
        image_hash = sha(path)
        assert image_hash == row['id']
        protected.append(path)
        before[str(path)] = image_hash
        image = cv2.imread(str(path))
        assert image is not None
        images.append(image)
        entry = dict(row=row,image_sha256=image_hash,original_width=image.shape[1],masked=None)
        mode = requested_mode(row)
        assert mode==row['target_mode']
        views = [('full',image,True)]
        if mode!='all':
            views.append(('masked',*filter_color(image,mode)))
        for name,view,present in views:
            array,width=prepare_image(view,'bgr')
            assert array.shape==(3,48,320) and array.dtype==np.float32
            info=dict(resized_width=width,mask_present=bool(present),
                      prepared_input_sha256=hashlib.sha256(array.tobytes()).hexdigest())
            entry[name]=info
            jobs.append((row['id'],name,array,info))
        entries.append(entry)
    write('protected-hashes-before.json',before)
    write('declaration.json', dict(schema=SCHEMA, shifts=list(SHIFTS), device='cpu',
        tensor_shape=[3,48,320],channel_order='bgr',requested_mode='canonical tax_captcha.requested_mode',
        transform='prepared tensor horizontal shifts -1,0,+1 pixels; zero fill, opposite edge crop; no wrap',
        average='normalize_model_probabilities per view and shift, then arithmetic float64 probability mean',
        time_alignment='same 40 bins; no realignment; approximation for sub-time-bin input shifts',
        coordinate_mapping='retain original resized_width and original_width for every shift and mean',
        decoder=dict(method='greedy',top_k=16,allowed_indices='all original classes'),
        color_config=config,config_source=str(REFERENCE),config_fitted='prior TRAIN only; no refit',
        array_check=check_shift(),val_n=len(rows),views_n=len(jobs),forbidden_test_inference=False,
        parameters_fitted_on_val=False,registration_or_promotion=False))
    write('provenance.json',dict(schema=SCHEMA,script_sha256=sha(__file__),
        python=sys.version,python_executable=sys.executable,torch=torch.__version__,
        numpy=np.__version__,opencv=cv2.__version__,platform=platform.platform(),pid=os.getpid(),
        torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
        model=str(MODEL),data=str(DATA),source_command=' '.join(sys.argv),
        exposure='read_records(data, reviewed, val) only; original dataset snapshot parsed by shared helper; only VAL images opened; no assisted labels',
        probability_policy=PROBABILITY_POLICY))
    print(json.dumps(dict(stage='loading_model',pid=os.getpid(),val_n=len(rows),views_n=len(jobs),device='cpu')),flush=True)
    model,characters=load_model(MODEL,'cpu')
    assert len(characters)==3634
    model.eval()
    assert all(p.device.type=='cpu' for p in model.parameters())
    (OUT/'probabilities').mkdir(exist_ok=False)
    manifest=dict(schema=SCHEMA,characters=characters,source_data=str(DATA),model=str(MODEL),
        shifts=list(SHIFTS),padded_width=320,time_bins=40,top_k=16,records=entries,
        probability_policy=PROBABILITY_POLICY,validated_runtime_cache=False)
    try:
        for start in range(0,len(jobs),4):
            chunk=jobs[start:start+4]
            arrays=np.stack([shift_zero(job[2],dx) for job in chunk for dx in SHIFTS])
            with torch.inference_mode():
                output=model(torch.from_numpy(arrays)).last_hidden_state.float().cpu().numpy()
            assert output.shape==(len(chunk)*3,40,len(characters))
            for j,(ident,name,_,info) in enumerate(chunk):
                p=normalize_model_probabilities(output[j*3:(j+1)*3])
                distributions={'baseline':p[1], 'mean':p.mean(axis=0)}
                for variant,values in distributions.items():
                    packed=pack_ctc(values,[range(len(characters))],top_k=16)
                    rel=Path('probabilities')/(ident+'-'+name+'-'+variant+'.npz')
                    np.savez_compressed(OUT/rel,**packed)
                    info[variant]=dict(path=rel.as_posix(),sha256=sha(OUT/rel),
                        normalized_dense_sha256=hashlib.sha256(values.tobytes()).hexdigest())
                    info[variant]['decoded']=prediction_from_cache(packed,characters,method='greedy',
                        original_width=next(e['original_width'] for e in entries if e['row']['id']==ident),
                        resized_width=info['resized_width'],padded_width=320,top_k=16)
                    info[variant]['decoded']['mask_present']=info['mask_present']
            print(json.dumps(dict(stage='inference',views_done=min(start+4,len(jobs)),views_n=len(jobs),seconds=time.perf_counter()-started)),flush=True)
        predictions={}
        metrics={}
        for variant in ('baseline','mean'):
            predictions[variant]=[]
            for row,image,entry in zip(rows,images,entries):
                full=entry['full'][variant]['decoded']
                masked=entry['masked'][variant]['decoded'] if entry['masked'] else None
                result=build_business_result(image,full,masked,row['target_mode'],config)
                predictions[variant].append(dict(id=row['id'],split='val',
                    full_text=result['full_text'],full_colors=result['full_colors'],
                    target_mode=result['target_mode'],answer=result['answer'],status=result['status'],
                    selected_view=result['selected_view'],text_truth=row['text'],answer_truth=row['truth_answer']))
            metrics[variant]=score_business(rows,predictions[variant])
        parity=metrics['baseline']==reference['val']
        changes=[]
        for row,a,b in zip(rows,predictions['baseline'],predictions['mean']):
            ac=a['answer'].upper()==row['truth_answer'].upper()
            bc=b['answer'].upper()==row['truth_answer'].upper()
            if a!=b:
                changes.append(dict(id=row['id'],baseline=a,mean=b,
                    business_baseline_correct=ac,business_mean_correct=bc))
        delta=metrics['mean']['business_exact']-metrics['baseline']['business_exact']
        report=dict(schema=SCHEMA,val_n=111,test_evaluated=False,all_rows_included=True,
            device='cpu',baseline_parity=parity,reference_val=reference['val'],
            metrics=metrics,delta_business_exact=delta,
            paired_business_fixes=sum(not c['business_baseline_correct'] and c['business_mean_correct'] for c in changes),
            paired_business_regressions=sum(c['business_baseline_correct'] and not c['business_mean_correct'] for c in changes),
            conclusion=('VAL monitor gain' if delta>0 else 'no VAL monitor gain') if parity else 'baseline parity failed; no gain claim',
            limitations='Development VAL monitor only; no final accuracy claim. Same-bin probability mean has no time realignment.',
            seconds=time.perf_counter()-started)
        write('predictions.json',predictions)
        write('paired-changes.json',changes)
        write('monitor-manifest.json',manifest)
        report['manifest_sha256']=sha(OUT/'monitor-manifest.json')
        write('metrics.json',report)
        print(json.dumps(report,ensure_ascii=False),flush=True)
    finally:
        after={str(p):sha(p) for p in protected}
        write('protected-hashes-after.json',after)
        comparison=dict(all_unchanged=before==after,n=len(before),
                        changed=[p for p in before if before[p]!=after.get(p)])
        write('preservation-check.json',comparison)
        assert comparison['all_unchanged'], comparison

if __name__=='__main__':
    main()
