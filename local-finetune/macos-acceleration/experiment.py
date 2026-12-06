"""Reproducible shape study, segmented profiling and opt-in MPS experiments.

All images and CTC targets are synthetic. Never opens a dataset or truth file.
Segmentation synchronizes boundaries and changes scheduling; only unsegmented
end-to-end samples determine the experimental adoption decision.
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import platform
import os
import statistics
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from accelerator_guard import exclusive_diagnostics
from metal_row_norm import compile_library,row_softmax,row_log_softmax
from compact_ctc import compact_softmax,decode_compact,compact_stats

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from mps_ocr import load_model,prepare_image,freeze_bn,synchronize
from ctc_tokens import decode_probabilities
from colors import filter_color

DEFAULT_MODEL=Path('/path/to/captcha-assets/new3291-goal-20261206/models/hf-v5-average-train-expanded-v1')

def adoption_decision(native,candidate,numerical_parity,real_validation_passed=False):
    speedup=statistics.median(native)/statistics.median(candidate)
    enough=min(len(native),len(candidate))>=7
    candidate_ok=bool(enough and numerical_parity and speedup>=1.05)
    adopt=bool(candidate_ok and real_validation_passed)
    return dict(adopt=adopt,benchmark_candidate=candidate_ok,real_validation_passed=bool(real_validation_passed),speedup=speedup,numerical_parity=bool(numerical_parity),enough_samples=enough,
                criterion='>=7 end-to-end samples, all measured numerical parity, >=5% median improvement; adopt additionally requires real TRAIN/VAL parity')


def stability_decision(first,reverse):
    stable=bool(first['benchmark_candidate'] and reverse['benchmark_candidate'])
    return dict(recommend_isolated_integration=stable,adopt=False,
                first_order_speedup=first['speedup'],reverse_order_speedup=reverse['speedup'],
                reason='Both independent orders require >=5% median improvement, >=7 samples and numerical parity; synthetic training still needs separately versioned real-data integration.')

TRAIN_VARIANTS=[('original',False,False,None),('custom_norm',False,True,None),
                ('raw_head_native','logits',False,None),('raw_head_custom','logits',True,None),
                ('fused_adamw',False,False,True),('raw_head_fused_adamw','logits',False,True)]


def timed(fn,device):
    synchronize(device);start=time.perf_counter();value=fn();synchronize(device)
    return (time.perf_counter()-start)*1000,value

def summary(samples):
    return dict(samples_ms=samples,median_ms=statistics.median(samples),minimum_ms=min(samples),maximum_ms=max(samples))

@contextlib.contextmanager
def candidate_head(model,enabled):
    """Modify only this isolated model instance; restore its original forward."""
    if not enabled:yield;return
    from transformers.modeling_outputs import BaseModelOutputWithNoAttention
    original=model.head.forward
    def forward(head,hidden_states,**kwargs):
        outputs=head.encoder(hidden_states,**kwargs)
        logits=head.head(outputs.last_hidden_state)
        normalized=logits if enabled=='logits' else row_softmax(logits.float()).to(logits.dtype)
        return BaseModelOutputWithNoAttention(last_hidden_state=normalized,hidden_states=outputs.hidden_states)
    model.head.forward=types.MethodType(forward,model.head)
    try:yield
    finally:model.head.forward=original

def shapes(model):
    rows=[];handles=[]
    for name,module in model.named_modules():
        if isinstance(module,(torch.nn.Conv2d,torch.nn.Linear,torch.nn.LayerNorm)):
            def hook(m,inputs,out,name=name):
                rows.append(dict(name=name,type=type(m).__name__,input=list(inputs[0].shape),output=list(out.shape),contiguous=inputs[0].is_contiguous()))
            handles.append(module.register_forward_hook(hook))
    model.eval()
    try:
        with torch.inference_mode():out=model(torch.zeros(1,3,48,320)).last_hidden_state
    finally:
        for handle in handles:handle.remove()
    return dict(logits_shape=list(out.shape),operators=rows)

def microbench(device,repeats):
    rows=[];rng=torch.Generator(device='cpu').manual_seed(1337)
    cold={}
    if device=='mps':
        x=torch.randn(1,40,3635,generator=rng).to(device)
        compile_ms,_=timed(compile_library,device)
        first_ms,_=timed(lambda:row_log_softmax(x),device)
        native_first_ms,_=timed(lambda:x.log_softmax(-1),device)
        cold['custom_compile_and_sync_ms']=compile_ms
        cold['custom_first_dispatch_and_sync_ms']=first_ms
        cold['native_first_dispatch_and_sync_ms']=native_first_ms
        cold['compile_first_dispatch_and_sync_ms']=compile_ms+first_ms
        cold['compile_note']='Cold custom library in this process; system Metal caches may persist. MPS context initialization and input allocation occur before this measurement.'
    for batch in (1,8):
        host=torch.randn(batch,40,3635,generator=rng);x=host.to(device)
        copy_in=[timed(lambda:host.to(device),device)[0] for _ in range(repeats)]
        copy_out=[timed(lambda:x.cpu(),device)[0] for _ in range(repeats)]
        for name,custom,native in [('log_softmax',row_log_softmax,lambda t:t.log_softmax(-1)),('softmax',row_softmax,lambda t:t.softmax(-1))]:
            for fn in (native,custom):
                for _ in range(3):timed(lambda:fn(x),device)
            a=[];b=[]
            for i in range(repeats):
                order=[('native',native),('custom',custom)] if i%2==0 else [('custom',custom),('native',native)]
                for label,fn in order:
                    ms,y=timed(lambda:fn(x),device);(a if label=='native' else b).append(ms)
            actual=custom(x).cpu();expected=native(host)
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-5)
            # Native MPS comparison is also tested, independently from CPU reference.
            torch.testing.assert_close(actual,native(x).cpu(),rtol=2e-5,atol=3e-5)
            rows.append(dict(operation=name,shape=list(x.shape),native=summary(a),custom=summary(b),
                             copy_in=summary(copy_in),copy_out=summary(copy_out),max_abs_error=float((actual-expected).abs().max())))
    return dict(cold=cold,rows=rows)

def inference(model,chars,device,batch,repeats):
    rng=np.random.default_rng(20261206)
    images=[rng.integers(0,256,size=(48,160+(i%3)*50,3),dtype=np.uint8) for i in range(batch)]
    def preprocessing():return np.stack([prepare_image(image,'bgr')[0] for image in images])
    arrays=preprocessing()
    def pipeline():
        x=torch.from_numpy(preprocessing()).to(device)
        with torch.inference_mode():out=model(x).last_hidden_state.float().cpu().numpy()
        return out,decode_probabilities(out,chars)
    samples={False:[],True:[]};outputs={};segments={}
    model.eval()
    for enabled in (False,True):
        with candidate_head(model,enabled):
            for _ in range(2):timed(pipeline,device)
            row={}
            ms,prepared=timed(preprocessing,device);row['preprocess_ms']=ms
            ms,x=timed(lambda:torch.from_numpy(prepared).to(device),device);row['copy_in_ms']=ms
            with torch.inference_mode():ms,out=timed(lambda:model(x).last_hidden_state,device)
            row['forward_ms']=ms
            ms,prob=timed(lambda:out.float().cpu().numpy(),device);row['copy_out_ms']=ms
            ms,_=timed(lambda:decode_probabilities(prob,chars),device);row['decode_ms']=ms
            segments[str(enabled)]=row
    for i in range(repeats):
        for enabled in ([False,True] if i%2==0 else [True,False]):
            with candidate_head(model,enabled):
                ms,output=timed(pipeline,device);samples[enabled].append(ms);outputs[enabled]=output
    torch.testing.assert_close(torch.from_numpy(outputs[False][0]),torch.from_numpy(outputs[True][0]),rtol=3e-5,atol=3e-6)
    text_parity=[r['raw_text'] for r in outputs[False][1]]==[r['raw_text'] for r in outputs[True][1]]
    return dict(batch=batch,native=summary(samples[False]),custom=summary(samples[True]),segments=segments,
                output_parity=True,decode_parity=text_parity,decision=adoption_decision(samples[False],samples[True],text_parity))


def compact_inference(model,chars,device,batch,repeats):
    stats_before=compact_stats();rng=np.random.default_rng(20261206)
    images=[rng.integers(0,256,size=(48,160+(i%3)*50,3),dtype=np.uint8) for i in range(batch)]
    variants=['original_dense','native_compact','metal_compact'];samples={key:[] for key in variants}
    def pipeline(variant):
        x=torch.from_numpy(np.stack([prepare_image(image,'bgr')[0] for image in images])).to(device)
        with torch.inference_mode():
            if variant=='original_dense':
                dense=model(x).last_hidden_state.float().cpu().numpy()
                return {'decoded':decode_probabilities(dense,chars),'dense':dense}
            with candidate_head(model,'logits'):
                logits=model(x).last_hidden_state.float()
                if variant=='native_compact':p,i=logits.softmax(-1).max(-1)
                else:p,i=compact_softmax(logits)
                p=p.cpu().numpy();i=i.cpu().numpy()
                return {'decoded':decode_compact(p,i,chars),'probabilities':p,'indices':i}
    model.eval();parity=True;maximum_confidence_error=0.;maximum_probability_error=0.;index_mismatches=0
    for key in variants:
        for _ in range(2):timed(lambda:pipeline(key),device)
    for repeat in range(repeats):
        outputs={}
        for key in variants[repeat%3:]+variants[:repeat%3]:
            ms,out=timed(lambda:pipeline(key),device);samples[key].append(ms);outputs[key]=out
        native=outputs['original_dense'];expected_indices=native['dense'].argmax(-1);expected_p=native['dense'].max(-1)
        for key in variants[1:]:
            actual=outputs[key]
            mismatches=int(np.count_nonzero(actual['indices']!=expected_indices));index_mismatches+=mismatches
            probability_error=float(np.abs(actual['probabilities']-expected_p).max())
            maximum_probability_error=max(maximum_probability_error,probability_error)
            parity=bool(parity and mismatches==0 and np.allclose(actual['probabilities'],expected_p,rtol=3e-5,atol=3e-6))
            for a,b in zip(native['decoded'],actual['decoded']):
                error=abs(a['confidence']-b['confidence']);maximum_confidence_error=max(maximum_confidence_error,error)
                parity=bool(parity and a['raw_text']==b['raw_text'] and a['text']==b['text'] and error<=3e-5)
    return dict(batch=batch,variants={key:summary(value) for key,value in samples.items()},output_parity=parity,
                parity_scope='every measured round, every timestep index and winning probability, all decoded strings and confidence',
                index_mismatches=index_mismatches,max_confidence_absolute_error=maximum_confidence_error,
                max_winning_probability_absolute_error=maximum_probability_error,
                dense_host_bytes=batch*40*3635*4,compact_host_bytes=batch*40*(4+8),
                compact_kernel_stats_including_warmup={key:value-stats_before[key] for key,value in compact_stats().items()},
                tie_policy='native softmax->max on any logit gap <=1e-4 or nonfinite row; synchronization and fallback are included in timings',
                versus_original=adoption_decision(samples['original_dense'],samples['metal_compact'],parity),
                versus_native_compact=adoption_decision(samples['native_compact'],samples['metal_compact'],parity),
                scope='greedy only; no full probability export, beam search or calibration consumers')


def make_optimizer(parameters,fused=None):
    return torch.optim.AdamW(parameters,lr=1e-5,weight_decay=1e-4,fused=fused)

def train_experiment(model,device,batch,repeats,variants=None):
    """Six isolated arms preserve CTC, finite checks, clipping, AdamW and targets.

    Compare native/custom log_softmax independently of eliminating the unused
    probability head. Only an isolated instance is patched. Same initialization
    and synthetic steps per arm. No production trainer or checkpoint is changed.
    """
    cpu_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    original_modes={name:module.training for name,module in model.named_modules()}
    original_grads={name:None if parameter.grad is None else parameter.grad.detach().clone() for name,parameter in model.named_parameters()}
    pool_size=batch*4
    pool=np.random.default_rng(1729).standard_normal((pool_size,3,48,320),dtype=np.float32)*0.3
    length_list=[4+(i%2)*2 for i in range(pool_size)]
    encoded=[[1+(j%4) for j in range(length)] for length in length_list]
    captured={};handle=model.head.head.register_forward_hook(lambda m,inp,out:captured.update(logits=out))
    results={};states={}
    cpu_rng=torch.random.get_rng_state()
    mps_rng=torch.mps.get_rng_state() if device=='mps' else None
    stochastic=[dict(name=name,type=type(module).__name__,p=getattr(module,'p',getattr(module,'drop_prob',None)))
                for name,module in model.named_modules() if 'drop' in type(module).__name__.lower()]
    variants=TRAIN_VARIANTS if variants is None else variants
    try:
        for name,head_mode,custom,fused in variants:
            model.load_state_dict(cpu_state);model.train();freeze_bn(model)
            torch.random.set_rng_state(cpu_rng)
            if mps_rng is not None:torch.mps.set_rng_state(mps_rng)
            opt=make_optimizer(model.parameters(),fused=fused)
            norm_fn=row_log_softmax if custom else lambda x:x.log_softmax(-1)
            stage={};losses=[];norms=[];step_index=0
            indices=np.random.default_rng(7291).permutation(pool_size)
            def step(segmented=False):
                nonlocal step_index
                def stage_call(key,fn):
                    if not segmented:return fn()
                    ms,value=timed(fn,device);stage[key]=ms;return value
                def select_and_schedule():
                    epoch=1+step_index//4;batch_start=(step_index%4)*batch
                    ids=indices[batch_start:batch_start+batch]
                    progress=(epoch-1+batch_start/pool_size)/8
                    rate=1e-5*(.2+.8*.5*(1+math.cos(math.pi*progress)))*min(1.,epoch/2)
                    for group in opt.param_groups:group['lr']=rate
                    return ids
                ids=stage_call('index_and_learning_rate_ms',select_and_schedule)
                x=stage_call('host_gather_and_copy_in_ms',lambda:torch.from_numpy(pool[ids]).to(device))
                stage_call('zero_grad_ms',lambda:opt.zero_grad(set_to_none=True))
                stage_call('forward_ms',lambda:model(x))
                logits=captured['logits']
                def target_lists():
                    targets=[encoded[i] for i in ids];lengths=[length_list[i] for i in ids]
                    required=[len(t)+sum(x==y for x,y in zip(t,t[1:])) for t in targets]
                    if max(required)>logits.shape[1]:raise ValueError('CTC target impossible to align')
                    return targets,lengths
                targets,lengths=stage_call('target_lists_and_alignment_check_ms',target_lists)
                logp=stage_call('log_softmax_ms',lambda:norm_fn(logits.float()).transpose(0,1))
                def target_tensors():
                    return (torch.tensor(sum(targets,[]),dtype=torch.long,device=device),
                            torch.tensor([logits.shape[1]]*len(ids),dtype=torch.long),torch.tensor(lengths,dtype=torch.long))
                target_tensor,input_lengths,target_lengths=stage_call('ctc_target_tensor_build_and_copy_ms',target_tensors)
                loss=stage_call('ctc_ms',lambda:torch.nn.functional.ctc_loss(logp,target_tensor,input_lengths,target_lengths,blank=0,zero_infinity=False))
                def check():
                    if not torch.isfinite(loss).item():raise ValueError('non-finite CTC loss')
                stage_call('finite_check_and_sync_ms',check)
                stage_call('backward_ms',loss.backward)
                norm=stage_call('clip_norm_and_nonfinite_check_ms',lambda:torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
                stage_call('optimizer_ms',opt.step)
                loss_value=stage_call('loss_scalar_copy_ms',lambda:float(loss.detach().cpu()))
                norm_value=stage_call('norm_scalar_copy_ms',lambda:float(norm.detach().cpu()))
                step_index+=1
                return loss_value,norm_value
            with candidate_head(model,head_mode):
                first_ms,_=timed(lambda:step(segmented=True),device)
                first_stage=dict(stage)
                warm_ms,_=timed(lambda:step(segmented=True),device)
                warm_stage=dict(stage)
                samples=[]
                for _ in range(repeats):
                    ms,(loss_value,norm_value)=timed(step,device);samples.append(ms);losses.append(loss_value);norms.append(norm_value)
            results[name]=dict(first_step_ms=first_ms,first_step_segments_ms=first_stage,warm_segmented_step_ms=warm_ms,warm_step_segments_ms=warm_stage,end_to_end=summary(samples),losses=losses,grad_norms=norms)
            states[name]={k:v.detach().cpu().clone() for k,v in model.named_parameters()}
        for name,_,_,_ in variants:
            if name=='original':continue
            parity=True;failures=[];max_error=0.
            for parameter in states['original']:
                a=states['original'][parameter];b=states[name][parameter]
                max_error=max(max_error,float((a-b).abs().max()))
                try:torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)
                except AssertionError:parity=False;failures.append(parameter)
            loss_parity=np.allclose(results['original']['losses'],results[name]['losses'],rtol=2e-4,atol=2e-5)
            norm_parity=np.allclose(results['original']['grad_norms'],results[name]['grad_norms'],rtol=2e-4,atol=2e-5)
            results[name].update(parameter_parity=parity,parameter_failures=failures,parameter_max_abs_error=max_error,
                                 loss_parity=bool(loss_parity),grad_norm_parity=bool(norm_parity),
                                 decision=adoption_decision(results['original']['end_to_end']['samples_ms'],results[name]['end_to_end']['samples_ms'],parity and loss_parity and norm_parity))
        results['arm_order']=[variant[0] for variant in variants]
        results['synthetic_target_lengths']=length_list
        results['stochastic_modules']=stochastic
        results['optimizer_policy']='native AdamW baseline vs opt-in fused=True; same hyperparameters and clipping. Fused implementation supported by installed torch, actual MPS acceptance pending tests.'
        results['rng_policy']='Restore identical CPU RNG and MPS RNG (when using MPS) before every arm'
        results['scope']='Synthetic cached-pool step, including host indices/lr/gather and fresh target/length tensor construction/transfer; excludes epoch data preparation, real dataset cache behavior, validation and checkpoint I/O. Not production epoch throughput.'
        results['timing_limitation']='Arms run sequentially with identical optimizer initialization; thermal/order uncertainty remains. Segmented first-step timings include synchronization overhead. Synthetic alternating target lengths 4/6; no accuracy claim.'
        return results
    finally:
        handle.remove();captured.clear()
        model.load_state_dict(cpu_state)
        for name,module in model.named_modules():module.training=original_modes[name]
        for name,parameter in model.named_parameters():parameter.grad=original_grads[name]
        torch.random.set_rng_state(cpu_rng)
        if mps_rng is not None:torch.mps.set_rng_state(mps_rng)


def real_validation(model,chars,device,image_list,batch):
    """Exact greedy semantics on TRAIN/VAL image-only inputs, all five masks.

    This verifies numerical and decoded-output equivalence, never OCR accuracy.
    Candidate reads raw logits instead of the model's dense softmax output.
    Only image digests and aggregate parity/errors enter the report.
    """
    import cv2
    stats_before=compact_stats()
    paths=[Path(line.strip()) for line in image_list.read_text().splitlines() if line.strip()]
    if not paths:raise ValueError('real-validation image-list must not be empty')
    list_digest=hashlib.sha256(image_list.read_bytes()).hexdigest()
    audit_file=image_list.with_name('train-val-image-selection.json')
    audit=json.loads(audit_file.read_text()) if audit_file.exists() else {}
    verified_selection=bool(audit.get('image_list_sha256')==list_digest and audit.get('samples')==len(paths)
                            and audit.get('test_images')==0 and audit.get('split_counts',{}).get('train',0)>0
                            and audit.get('split_counts',{}).get('val',0)>0)
    model.eval();report=[]
    for color in ['all','black','red','blue','yellow']:
        failures=[];maximum_confidence_error=0.;maximum_probability_error=0.;count=0
        for start in range(0,len(paths),batch):
            chunk=paths[start:start+batch];arrays=[];keeps=[];digests=[]
            for path in chunk:
                image=cv2.imread(str(path))
                if image is None:raise ValueError('missing image in private image-list')
                masked,keep=filter_color(image,color)
                arrays.append(prepare_image(masked,'bgr')[0]);keeps.append(keep)
                digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
            x=torch.from_numpy(np.stack(arrays)).to(device)
            with torch.inference_mode():
                dense=model(x).last_hidden_state.float().cpu().numpy()
                native=decode_probabilities(dense,chars)
                with candidate_head(model,'logits'):
                    logits=model(x).last_hidden_state.float()
                    probabilities,indices=compact_softmax(logits)
                    probabilities=probabilities.cpu().numpy();indices=indices.cpu().numpy()
                compact=decode_compact(probabilities,indices,chars)
            expected_indices=dense.argmax(-1);expected_probabilities=dense.max(-1)
            maximum_probability_error=max(maximum_probability_error,float(np.abs(probabilities-expected_probabilities).max()))
            for i,(a,b,keep,digest) in enumerate(zip(native,compact,keeps,digests)):
                confidence_error=abs(a['confidence']-b['confidence'])
                maximum_confidence_error=max(maximum_confidence_error,confidence_error)
                same=(a['raw_text']==b['raw_text'] and a['text']==b['text']
                      and np.array_equal(indices[i],expected_indices[i])
                      and np.allclose(probabilities[i],expected_probabilities[i],rtol=3e-5,atol=3e-6)
                      and confidence_error<=3e-5
                      and ('suggested' if keep and a['text'] else 'needs_review')==('suggested' if keep and b['text'] else 'needs_review'))
                if not same:failures.append(dict(image_sha256=digest,confidence_error=confidence_error))
                count+=1
        report.append(dict(color=color,samples=count,parity=not failures,failures=failures,
                           max_confidence_absolute_error=maximum_confidence_error,max_winning_probability_absolute_error=maximum_probability_error))
    return dict(scope='greedy CTC only; TRAIN/VAL image-only; no truth labels or TEST',images=len(paths),
                image_list_sha256=list_digest,verified_train_val_selection=verified_selection,colors=report,parity=all(row['parity'] for row in report),
                compact_kernel_stats={key:value-stats_before[key] for key,value in compact_stats().items()})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--mode',choices=['shapes','micro','inference','train','real-validation','all'],default='shapes')
    p.add_argument('--image-list',type=Path,help='TRAIN/VAL-only image paths, no labels; never publish this local list')
    p.add_argument('--background-note',default='Not surveyed; diagnostic GPU access is serialized, not an absolute-idle-machine claim')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.batch<1 or args.repeats<1:p.error('batch and repeats must be positive')
    if args.mode=='shapes' and args.device!='cpu':p.error('shapes runs on CPU')
    if args.mode=='real-validation' and not args.image_list:p.error('real-validation requires --image-list')
    if args.device=='mps' and os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')=='1':p.error('disable silent MPS CPU fallback for this experiment')
    torch.set_num_threads(2)
    manager=exclusive_diagnostics() if args.device=='mps' else contextlib.nullcontext({'device':'cpu','guard':'no MPS operations'})
    with manager as evidence:
        result=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),machine=platform.machine(),torch=torch.__version__,device=args.device,model=str(args.model),synthetic_only=True,guard=evidence,repeats=args.repeats)
        result['background_activity_note']=args.background_note
        result['source_sha256']={file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in Path(__file__).parent.iterdir() if file.is_file() and file.suffix in {'.py','.metal'}}
        result['mps_environment']={key:os.environ.get(key) for key in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH','PYTORCH_MPS_PREFER_METAL','PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO']}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        try:
            if args.mode in ('micro','all'):result['micro']=microbench(args.device,args.repeats)
            if args.mode!='micro':
                model,chars=load_model(args.model,'cpu' if args.mode=='shapes' else args.device)
                if args.mode=='shapes':result['shapes']=shapes(model)
                if args.mode in ('inference','all'):
                    result['inference']=[inference(model,chars,args.device,b,args.repeats) for b in sorted(set([1,args.batch]))]
                    result['compact_inference']=[compact_inference(model,chars,args.device,b,args.repeats) for b in sorted(set([1,args.batch]))]
                if args.mode in ('train','all'):
                    result['train']=train_experiment(model,args.device,args.batch,args.repeats)
                    leaders=[name for name,_,_,_ in TRAIN_VARIANTS if name!='original' and result['train'][name]['decision']['benchmark_candidate']]
                    if leaders:
                        leader=max(leaders,key=lambda name:result['train'][name]['decision']['speedup'])
                        selected=next(variant for variant in TRAIN_VARIANTS if variant[0]==leader)
                        reverse=train_experiment(model,args.device,args.batch,args.repeats,variants=[selected,TRAIN_VARIANTS[0]])
                        result['train_reverse_verification']={'selected_candidate':leader,'round':reverse,
                            'stability':stability_decision(result['train'][leader]['decision'],reverse[leader]['decision'])}
                    else:
                        result['train_reverse_verification']={'selected_candidate':None,'stability':{'recommend_isolated_integration':False,'adopt':False,'reason':'No first-screen candidate met numerical/sample/5% margin; reject without further tuning.'}}
                if args.image_list and args.mode in ('real-validation','all'):
                    result['real_validation']=real_validation(model,chars,args.device,args.image_list,args.batch)
                    result['synthetic_only']=False
            validation=result.get('real_validation',{})
            real_ok=bool(validation.get('parity',False) and validation.get('verified_train_val_selection',False) and validation.get('images',0)>0)
            for row in result.get('compact_inference',[]):
                for key in ['versus_original','versus_native_compact']:
                    decision=row[key];decision['real_validation_passed']=real_ok
                    decision['adopt']=bool(args.device=='mps' and decision['benchmark_candidate'] and real_ok and row['output_parity'])
            result['adoption_scope']='Compact greedy only may pass real-image gate. Dense custom normalization and training arms remain benchmark candidates until separate relevant real-data validation.'
            result['status']='completed'
        except BaseException as error:
            result['status']='failed';result['error']=f'{type(error).__name__}: {error}';raise
        finally:args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({'output':str(args.output),'status':result['status'],'device':args.device}))

if __name__=='__main__':main()
