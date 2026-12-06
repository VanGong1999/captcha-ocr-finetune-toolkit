"""Bounded native MPS inference layout/batch probe; never modifies core scripts.

MPS runs require --transport-complete after root confirms known heavy CPU work
has finished. No training, custom normalization or optimizer candidates run here.
All timings include CPU preprocessing/layout conversion, transfer, unchanged
model softmax, full distribution copy, greedy decoding and synchronization.
"""
import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from collections import Counter
import cv2
import numpy as np
import torch
from accelerator_guard import ROOT,exclusive_diagnostics
sys.path.insert(0,str(ROOT/'scripts'))
from mps_ocr import load_model,prepare_image,synchronize
from ctc_tokens import decode_probabilities
from colors import filter_color

MODEL=Path('/path/to/captcha-assets/new3291-goal-20261206/models/hf-v5-average-train-expanded-v1')
FORMATS={'nchw':torch.contiguous_format,'channels_last':torch.channels_last}

class MemoryLimitReached(RuntimeError):
    def __init__(self,snapshot):
        super().__init__('60% of recommended MPS memory reached; stop current/larger batches')
        self.snapshot=snapshot

def memory_snapshot(device):
    if device!='mps':return dict(allocated_bytes=None,driver_bytes=None,recommended_bytes=None)
    return dict(allocated_bytes=torch.mps.current_allocated_memory(),driver_bytes=torch.mps.driver_allocated_memory(),recommended_bytes=torch.mps.recommended_max_memory())

def memory_limit_reached(snapshot,ratio=.60):
    limit=snapshot.get('recommended_bytes')
    if not limit:return False
    return any((snapshot.get(key) or 0)>ratio*limit for key in ['allocated_bytes','driver_bytes'])

def checked_memory(device):
    snapshot=memory_snapshot(device)
    if memory_limit_reached(snapshot):raise MemoryLimitReached(snapshot)
    return snapshot

def pair_order(index,reverse=False):
    return ['channels_last','nchw'] if (index+int(reverse))%2 else ['nchw','channels_last']

def pipeline(model,characters,images,device,layout):
    # Every call pays preprocessing and host memory-format conversion; the model
    # format is configured once, as an opt-in loader would do in a real process.
    arrays=np.stack([prepare_image(image,'bgr')[0] for image in images])
    host=torch.from_numpy(arrays).contiguous(memory_format=FORMATS[layout])
    inputs=host.to(device)
    with torch.inference_mode():probabilities=model(inputs).last_hidden_state.float().cpu().numpy()
    decoded=decode_probabilities(probabilities,characters)
    return dict(probabilities=probabilities,decoded=decoded,input_layout=layout,
                input_is_channels_last=host.is_contiguous(memory_format=torch.channels_last),
                device_input_is_channels_last=inputs.is_contiguous(memory_format=torch.channels_last),
                host_strides=list(host.stride()),device_strides=list(inputs.stride()))

def compare_outputs(native,candidate,keeps=None):
    a=native['probabilities'];b=candidate['probabilities']
    if a.shape!=b.shape:return dict(parity=False,error='probability shape differs',index_mismatches=-1)
    ai=a.argmax(-1);bi=b.argmax(-1)
    differences=np.abs(a-b)
    full_probability_parity=bool(np.allclose(a,b,rtol=3e-5,atol=3e-6))
    index_mismatches=int(np.count_nonzero(ai!=bi))
    decode_parity=True;status_parity=True;maximum_confidence_error=0.
    keeps=[True]*len(a) if keeps is None else keeps
    for ar,br,keep in zip(native['decoded'],candidate['decoded'],keeps):
        error=abs(ar['confidence']-br['confidence']);maximum_confidence_error=max(maximum_confidence_error,error)
        decode_parity=bool(decode_parity and ar['raw_text']==br['raw_text'] and ar['text']==br['text'] and error<=3e-5)
        status_parity=bool(status_parity and ('suggested' if keep and ar['text'] else 'needs_review')==('suggested' if keep and br['text'] else 'needs_review'))
    return dict(parity=bool(full_probability_parity and not index_mismatches and decode_parity and status_parity),
                full_probability_parity=full_probability_parity,index_mismatches=index_mismatches,
                decoded_case_confidence_parity=decode_parity,status_parity=status_parity,
                max_probability_absolute_error=float(differences.max()),
                max_winning_probability_absolute_error=float(np.abs(a.max(-1)-b.max(-1)).max()),
                max_confidence_absolute_error=maximum_confidence_error)

def timed_pipeline(model,characters,images,device,layout):
    synchronize(device);started=time.perf_counter()
    result=pipeline(model,characters,images,device,layout)
    synchronize(device)
    return (time.perf_counter()-started)*1000,result

def latency_summary(samples,batch):
    median=statistics.median(samples)
    return dict(samples_ms=samples,median_batch_ms=median,p90_batch_ms=float(np.percentile(samples,90)),
                minimum_batch_ms=min(samples),maximum_batch_ms=max(samples),images_per_second=batch*1000/median)

def benchmark_pair(models,characters,images,device,batch,warmup=3,repeats=9,reverse=False):
    memories=[checked_memory(device)];warm_parity=[];measured_parity=[];samples={key:[] for key in FORMATS};orders=[]
    input_metadata={}
    for index in range(warmup+repeats):
        outputs={};order=pair_order(index if index<warmup else index-warmup,reverse)
        for layout in order:
            milliseconds,output=timed_pipeline(models[layout],characters,images[:batch],device,layout)
            outputs[layout]=output
            memories.append(checked_memory(device))
            input_metadata[layout]={key:output[key] for key in ['input_layout','input_is_channels_last','device_input_is_channels_last','host_strides','device_strides']}
            if index>=warmup:samples[layout].append(milliseconds)
        parity=compare_outputs(outputs['nchw'],outputs['channels_last'])
        if index<warmup:warm_parity.append(parity)
        else:measured_parity.append(parity);orders.append(order)
    summaries={layout:latency_summary(values,batch) for layout,values in samples.items()}
    return dict(batch=batch,warmup=warmup,repeats=repeats,reverse_order=reverse,measured_orders=orders,
                variants=summaries,speedup=summaries['nchw']['median_batch_ms']/summaries['channels_last']['median_batch_ms'],
                parity=all(row['parity'] for row in warm_parity+measured_parity),
                warmup_parity=warm_parity,measured_round_parity=measured_parity,input_metadata=input_metadata,
                memory_snapshots=memories,memory_note='Synchronized post-call snapshots. Driver memory includes retained allocator pools; this is not a precise live-allocation peak trace.')

def integration_decision(first,reverse,real_parity):
    screen=bool(first['parity'] and first['repeats']>=9 and first['speedup']>=1.05)
    confirmation=bool(reverse is not None and reverse['parity'] and reverse['repeats']>=9 and reverse['speedup']>=1.05)
    recommend=bool(screen and confirmation and real_parity)
    return dict(recommend_optional_integration=recommend,first_screen_passed=screen,
                reverse_confirmation_passed=confirmation,real_mask_parity=bool(real_parity),
                action='Optional channels_last loader/input conversion for this same inference batch only' if recommend else 'Keep native NCHW',
                scope='Inference only; no automatic core edits, no training batch/LR/math changes; probability equivalence is not truth accuracy.')

def read_image_only_selection(image_list):
    paths=[Path(line.strip()) for line in image_list.read_text().splitlines() if line.strip()]
    if not paths:raise ValueError('image-only list is empty')
    audit_path=image_list.with_name('train-val-image-selection.json')
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    digest=hashlib.sha256(image_list.read_bytes()).hexdigest()
    images=[];image_digests=[]
    for path in paths:
        image=cv2.imread(str(path))
        if image is None:raise ValueError('missing image in private image-only list')
        images.append(image);image_digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
    verified=bool(audit.get('image_list_sha256')==digest and audit.get('samples')==len(paths) and audit.get('test_images')==0
                  and audit.get('split_counts',{}).get('train',0)>0 and audit.get('split_counts',{}).get('val',0)>0
                  and Counter(image_digests)==Counter(item.get('image_sha256') for item in audit.get('items',[])))
    if not verified:raise ValueError('require matching TRAIN/VAL selection audit, exact image hashes and zero TEST')
    return images,dict(images=len(images),image_list_sha256=digest,verified_train_val_selection=True,
                       split_counts=audit['split_counts'],test_images=0,image_sha256=image_digests)

def validate_real_masks(models,characters,images,device,batch):
    colors=[]
    for color in ['all','black','red','blue','yellow']:
        comparisons=[];snapshots=[]
        for start in range(0,len(images),batch):
            masked=[];keeps=[]
            for image in images[start:start+batch]:
                output,keep=filter_color(image,color);masked.append(output);keeps.append(keep)
            results={layout:pipeline(models[layout],characters,masked,device,layout) for layout in FORMATS}
            synchronize(device);snapshots.append(checked_memory(device))
            comparisons.append(compare_outputs(results['nchw'],results['channels_last'],keeps))
        colors.append(dict(color=color,samples=len(images),parity=all(row['parity'] for row in comparisons),
                           comparisons=comparisons,memory_snapshots=snapshots))
    return dict(batch=batch,parity=all(row['parity'] for row in colors),colors=colors,
                masked_cases=len(images)*5,scope='All class probabilities, every timestep index, raw/case strings, confidence and status; no truth labels or TEST.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--image-list',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','mps'],default='cpu')
    parser.add_argument('--transport-complete',action='store_true')
    parser.add_argument('--batches',type=int,nargs='+',default=[1,8,16,32])
    parser.add_argument('--warmup',type=int,default=3);parser.add_argument('--repeats',type=int,default=9)
    parser.add_argument('--background-note',default='Not surveyed; no absolute-idle-machine claim')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.device=='mps' and not args.transport_complete:parser.error('MPS timing requires root transport-complete signal; CPU implementation tests may run first')
    if sorted(set(args.batches))!=args.batches or any(batch not in [1,8,16,32] for batch in args.batches):parser.error('bounded increasing batch subset of 1/8/16/32 required')
    if args.warmup<1 or args.repeats<1:parser.error('positive warmup/repeats required')
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')=='1':parser.error('disable silent MPS CPU fallback')
    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    manager=exclusive_diagnostics() if args.device=='mps' else contextlib.nullcontext({'device':'cpu'})
    result=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),device=args.device,torch=torch.__version__,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_name=args.model.name,
                batches=args.batches,warmup=args.warmup,repeats=args.repeats,background_activity_note=args.background_note,
                transport_complete_signal=args.transport_complete,memory_stop_ratio=.60,
                benchmark_scope='Images preloaded outside timing; each call includes preprocess/host layout/copy/unchanged model+softmax/full score CPU copy/greedy decode/sync; no disk read timing.')
    with manager as evidence:
        result['guard']=evidence
        try:
            images,selection=read_image_only_selection(args.image_list);result['selection']=selection
            native,chars=load_model(args.model,'cpu');native.eval()
            candidate=copy.deepcopy(native).to(memory_format=torch.channels_last)
            models={}
            setup={}
            for layout,model in [('nchw',native),('channels_last',candidate)]:
                started=time.perf_counter();models[layout]=model.to(args.device,memory_format=FORMATS[layout]).eval();synchronize(args.device)
                setup[layout]={'model_layout_and_device_setup_ms':(time.perf_counter()-started)*1000}
            result['one_time_model_setup']=setup;result['initial_memory']=checked_memory(args.device)
            result['first_screen']=[];result['real_validation_by_batch']={};result['reverse_confirmation']=[]
            result['decisions']=[];result['stopped_for_memory']=None
            for batch in args.batches:
                try:
                    checked_memory(args.device)
                    first=benchmark_pair(models,chars,images,args.device,batch,args.warmup,args.repeats)
                    result['first_screen'].append(first)
                    screen=integration_decision(first,None,False)['first_screen_passed']
                    if screen:
                        validation=validate_real_masks(models,chars,images,args.device,batch)
                        result['real_validation_by_batch'][str(batch)]=validation
                        if validation['parity']:
                            reverse=benchmark_pair(models,chars,images,args.device,batch,args.warmup,args.repeats,reverse=True)
                            result['reverse_confirmation'].append(reverse)
                        else:reverse=None
                        decision=integration_decision(first,reverse,validation['parity'])
                    else:decision=integration_decision(first,None,False)
                    decision['batch']=batch;result['decisions'].append(decision)
                except MemoryLimitReached as error:
                    result['stopped_for_memory']={'at_batch':batch,'snapshot':error.snapshot,'action':'stopped current/larger batches; memory watermarks unchanged'};break
                except RuntimeError as error:
                    if 'out of memory' not in str(error).lower():raise
                    result['stopped_for_memory']={'at_batch':batch,'error':str(error),'snapshot':memory_snapshot(args.device),'action':'stopped current/larger batches; memory watermarks unchanged'};break
            # Even a negative screen receives the requested original 375-case
            # equivalence check at an already-tested safe batch, never larger.
            if not result['real_validation_by_batch'] and result['first_screen'] and not result['stopped_for_memory']:
                safe_batches=[row['batch'] for row in result['first_screen']]
                validation_batch=8 if 8 in safe_batches else safe_batches[0]
                result['real_validation_by_batch'][str(validation_batch)]=validate_real_masks(models,chars,images,args.device,validation_batch)
            for decision in result['decisions']:
                validation=result['real_validation_by_batch'].get(str(decision['batch']))
                decision['real_mask_validation_status']='passed' if validation and validation['parity'] else ('failed' if validation else 'not_run')
                if validation:decision['real_mask_parity']=validation['parity']
            if args.device!='mps':
                for decision in result['decisions']:decision['recommend_optional_integration']=False;decision['action']='CPU functional run only; no MPS recommendation'
            result['native_batch_throughput']=[dict(batch=row['batch'],**row['variants']['nchw']) for row in result['first_screen']]
            result['batch_sweep_limit']='Throughput/latency/resource description only; changing production inference batch needs its own relevant integration gate. Training batch is unchanged.'
            result['status']='completed'
        except BaseException as error:
            result['status']='failed';result['error']=f'{type(error).__name__}: {error}';raise
        finally:
            result['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({'output':str(args.output),'status':result['status'],'recommended_batches':[row['batch'] for row in result['decisions'] if row['recommend_optional_integration']]}))

if __name__=='__main__':main()
