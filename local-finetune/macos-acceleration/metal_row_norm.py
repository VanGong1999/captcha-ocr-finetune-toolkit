"""Experimental FP32 row softmax/log_softmax for OCR MPS; opt-in, never auto-patched.

CPU, noncontiguous, empty and non-FP32 tensors use native PyTorch. MPS shader
compiles on the first supported call. First-order autograd only; native PyTorch
must be used for higher-order differentiation. Compilation/runtime errors are
intentional visible errors in this experimental path, never silent fallbacks.
"""
from pathlib import Path
import torch
import platform
from torch.autograd.function import once_differentiable

_library = None

def compile_library():
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(Path(__file__).with_name('row_norm.metal').read_text())
    return _library

class _RowNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,logarithmic):
        y=torch.empty_like(x)
        cols=x.shape[-1]; rows=x.numel()//cols
        compile_library().row_norm_forward(x,y,cols,int(logarithmic),threads=[rows*256,1,1],group_size=[256,1,1])
        ctx.save_for_backward(y);ctx.logarithmic=logarithmic
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        (y,)=ctx.saved_tensors;dx=torch.empty_like(y);grad=grad.contiguous()
        cols=y.shape[-1];rows=y.numel()//cols
        compile_library().row_norm_backward(y,grad,dx,cols,int(ctx.logarithmic),threads=[rows*256,1,1],group_size=[256,1,1])
        return dx,None

def _dispatch(x,logarithmic):
    eligible=(platform.machine()=='arm64' and x.device.type=='mps' and x.dtype==torch.float32 and x.ndim>0
              and x.numel()>0 and x.is_contiguous() and 0<x.shape[-1]<2**31)
    if eligible:return _RowNorm.apply(x,logarithmic)
    return x.log_softmax(-1) if logarithmic else x.softmax(-1)

def row_log_softmax(x):
    """Stable normalization over the final dimension, with a first derivative."""
    return _dispatch(x,True)

def row_softmax(x):
    """Final-dimension probabilities for the project's CTC head."""
    return _dispatch(x,False)
