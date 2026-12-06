"""Versioned MPS/CUDA CTC fine tuning of official PP-OCRv5 PyTorch weights."""
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from mps_ocr import load_model,prepare_image,infer_rows,read_records,freeze_bn,synchronize,save_records
from ctc_tokens import encode_texts
from run_registry import register_external_run
from identity import dataset_identity

ROOT=Path(__file__).resolve().parents[1]


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--device',default='mps');p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--patience',type=int,default=6)
    p.add_argument('--channel-order',choices=['bgr','rgb'],default='bgr');p.add_argument('--resume',type=Path)
    a=p.parse_args();a.run.mkdir(parents=True,exist_ok=False)
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('disable silent MPS CPU fallback for this experiment')
    torch.manual_seed(20261201);np.random.seed(20261201);random.seed(20261201);torch.set_num_threads(2)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(torch=torch.__version__,seed=20261201,loss='raw logits -> log_softmax -> torch CTCLoss',freeze_bn_statistics=True)
    (a.run/'config.json').write_text(json.dumps(config,indent=2))
    (a.run/'invocation.json').write_text(json.dumps(dict(config_only=False,framework='pytorch',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    identity=dataset_identity(a.data,ROOT/'vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt')
    (a.run/'dataset-identity.json').write_text(json.dumps(identity,indent=2));register_external_run(ROOT,a.run)
    try:
        model,chars=load_model(a.model,a.device)
        train=read_records(a.data,'reviewed','train');val=read_records(a.data,'reviewed','val')
        arrays=np.stack([prepare_image(cv2.imread(str(a.data/r['image'])),a.channel_order)[0] for r in train])
        encoded,lengths=encode_texts([r['text'] for r in train],chars)
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
        captured={};hook=model.head.head.register_forward_hook(lambda module,inputs,out:captured.update(logits=out))
        start_epoch=0;best=(-1,-float('inf'));best_epoch=0;stale=0
        if a.resume:
            previous=torch.load(a.resume,map_location='cpu',weights_only=False)
            if previous['dataset_identity']!=identity or previous['characters']!=chars:raise ValueError('resume identity mismatch')
            model.load_state_dict(previous['model'],strict=True);optimizer.load_state_dict(previous['optimizer'])
            torch.set_rng_state(previous['torch_rng']);np.random.set_state(previous['numpy_rng'])
            if 'python_rng' in previous:random.setstate(previous['python_rng'])
            start_epoch=previous['epoch'];best=tuple(previous['best']);best_epoch=previous['best_epoch']
            if a.epochs<=start_epoch:raise ValueError('target epochs must exceed completed epochs')
        baseline_records,baseline=infer_rows(model,chars,val,a.data,a.device,a.batch,a.channel_order)
        save_records(a.run/'baseline-validation.jsonl',baseline_records)
        (a.run/'baseline-metrics.json').write_text(json.dumps(baseline,indent=2))
        print('baseline',json.dumps(baseline),flush=True)
        began=time.perf_counter();history=[]
        for epoch in range(start_epoch+1,a.epochs+1):
            model.train();freeze_bn(model);indices=np.random.permutation(len(train));losses=[];grad_norms=[]
            epoch_start=time.perf_counter()
            for batch_start in range(0,len(indices),a.batch):
                ids=indices[batch_start:batch_start+a.batch];progress=(epoch-1+batch_start/len(indices))/a.epochs
                rate=a.lr*(.2+.8*.5*(1+math.cos(math.pi*progress)))*min(1.,epoch/2)
                for group in optimizer.param_groups:group['lr']=rate
                inputs=torch.from_numpy(arrays[ids]).to(a.device);optimizer.zero_grad(set_to_none=True);model(inputs)
                logits=captured['logits'];targets=[encoded[i] for i in ids];target_lengths=[lengths[i] for i in ids]
                required=[len(t)+sum(x==y for x,y in zip(t,t[1:])) for t in targets]
                if max(required)>logits.shape[1]:raise ValueError('CTC target impossible to align')
                loss=torch.nn.functional.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),
                    torch.tensor(sum(targets,[]),dtype=torch.long,device=a.device),
                    torch.tensor([logits.shape[1]]*len(ids),dtype=torch.long),torch.tensor(target_lengths,dtype=torch.long),
                    blank=0,zero_infinity=False)
                if not torch.isfinite(loss).item():raise ValueError('non-finite CTC loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach().cpu()));grad_norms.append(float(norm.detach().cpu()))
            synchronize(a.device)
            predictions,metric=infer_rows(model,chars,val,a.data,a.device,a.batch,a.channel_order)
            target_predictions,target_metric=infer_rows(model,chars,val,a.data,a.device,a.batch,a.channel_order,target=True)
            save_records(a.run/f'epoch-{epoch:03d}-validation.jsonl',predictions)
            save_records(a.run/f'epoch-{epoch:03d}-target-validation.jsonl',target_predictions)
            score=(metric['accepted_exact'],-metric['cer']);improved=score>best
            if improved:best=score;best_epoch=epoch;stale=0
            else:stale+=1
            row=dict(epoch=epoch,mean_ctc_loss=float(np.mean(losses)),max_grad_norm=max(grad_norms),learning_rate=rate,
                     full=metric,target=target_metric,seconds=time.perf_counter()-epoch_start,improved=improved)
            history.append(row)
            checkpoint=a.run/f'epoch-{epoch:03d}.pt'
            state=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),epoch=epoch,
                       best=best,best_epoch=best_epoch,characters=chars,dataset_identity=identity,config=config,
                       torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),metrics=row)
            torch.save(state,checkpoint)
            (checkpoint.with_suffix('.pt.sha256')).write_text(hashlib.sha256(checkpoint.read_bytes()).hexdigest()+'  '+checkpoint.name+'\n')
            (a.run/f'epoch-{epoch:03d}-metrics.json').write_text(json.dumps(row,indent=2))
            if improved:(a.run/'best.json').write_text(json.dumps(dict(epoch=epoch,checkpoint=str(checkpoint),selection_split='val',metrics=row),indent=2))
            print(json.dumps({k:row[k] for k in ['epoch','mean_ctc_loss','seconds','improved']}),
                  'val',metric['accepted_exact'],'/22 CER',metric['cer'],'target',target_metric['accepted_exact'],'/22',flush=True)
            if stale>=a.patience:print('validation patience reached',flush=True);break
        hook.remove()
        (a.run/'history.json').write_text(json.dumps(history,indent=2))
        (a.run/'summary.json').write_text(json.dumps(dict(completed_epochs=history[-1]['epoch'],best_epoch=best_epoch,
            best_validation_exact=best[0],best_validation_cer=-best[1],elapsed_seconds=time.perf_counter()-began,device=a.device),indent=2))
        (a.run/'exit-code.txt').write_text('0\n')
    except BaseException:
        (a.run/'exit-code.txt').write_text('1\n');raise
