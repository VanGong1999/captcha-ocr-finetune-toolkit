"""Compact greedy CTC only; not for beam search, calibration or probability export.

Preserves each timestep's argmax index and winning softmax probability. For
float32 contiguous MPS logits, a fused Metal kernel avoids B*T*C materialization.
All other inputs use native PyTorch. This API intentionally forbids autograd.
"""
import numpy as np
import torch
import platform
from metal_row_norm import compile_library

_stats={"kernel_calls":0,"rows":0,"native_tie_fallback_rows":0}

def compact_stats():
    return dict(_stats)

def compact_softmax(logits):
    if logits.requires_grad:raise ValueError('compact_softmax is inference only; detach under no_grad')
    eligible=(platform.machine()=='arm64' and logits.device.type=='mps' and logits.dtype==torch.float32 and logits.ndim>0
              and logits.numel()>0 and logits.is_contiguous() and 0<logits.shape[-1]<2**31)
    if not eligible:return logits.softmax(-1).max(-1)
    shape=logits.shape[:-1]
    probabilities=torch.empty(shape,device=logits.device,dtype=torch.float32)
    indices=torch.empty(shape,device=logits.device,dtype=torch.int64)
    ambiguous=torch.empty(shape,device=logits.device,dtype=torch.int32)
    columns=logits.shape[-1];rows=logits.numel()//columns
    compile_library().row_softmax_top1(logits,probabilities,indices,columns,ambiguous,threads=[rows*256,1,1],group_size=[256,1,1])
    # Native softmax can round distinct logits to identical probabilities. Its
    # first-index tie rule must be preserved, including blank/repeat behavior.
    # The explicit count causes a host synchronization on every custom call;
    # this overhead and any selected-row native fallback belong in benchmarks.
    count=int(ambiguous.sum(dtype=torch.int32).item())
    _stats['kernel_calls']+=1;_stats['rows']+=rows;_stats['native_tie_fallback_rows']+=count
    if count:
        mask=ambiguous.reshape(-1).bool()
        native_p,native_i=logits.reshape(-1,columns)[mask].softmax(-1).max(-1)
        probabilities.reshape(-1)[mask]=native_p
        indices.reshape(-1)[mask]=native_i
    return probabilities,indices

def decode_compact(probabilities,indices,characters):
    probabilities=np.asarray(probabilities);indices=np.asarray(indices)
    if probabilities.shape!=indices.shape or indices.ndim!=2:raise ValueError('expected matching batch x time arrays')
    result=[]
    for row,sample in zip(indices,probabilities):
        text=[];raw=[];scores=[]
        for t,index in enumerate(row):
            if index and (t==0 or index!=row[t-1]):
                c=characters[int(index)];raw.append(c)
                text.append(''.join(v.upper() if 'a'<=v<='z' else v for v in c));scores.append(float(sample[t]))
        result.append(dict(text=''.join(text),raw_text=''.join(raw),confidence=float(np.mean(scores)) if scores else 0.))
    return result
