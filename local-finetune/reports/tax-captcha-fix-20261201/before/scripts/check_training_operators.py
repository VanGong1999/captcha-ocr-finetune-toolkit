"""Small CPU operator probes, including exact CTC path enumeration and finite differences."""
import itertools
import json
import math
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import paddle


def collapse(path):
    return tuple(c for i,c in enumerate(path) if c != 0 and (i==0 or path[i-1]!=c))


if __name__ == '__main__':
    paddle.set_device('cpu');paddle.seed(20261201)
    logits=np.random.default_rng(20261201).normal(0,.3,(6,2,4)).astype('float32')
    labels=paddle.to_tensor([[1,1],[2,3]],dtype='int32')
    lengths=paddle.to_tensor([6,6],dtype='int64')
    target_lengths=paddle.to_tensor([2,2],dtype='int64')
    ctc=paddle.nn.CTCLoss(blank=0,reduction='none')
    x=paddle.to_tensor(logits,stop_gradient=False);actual=ctc(x,labels,lengths,target_lengths)
    probs=paddle.nn.functional.softmax(x,axis=-1).numpy();expected=[]
    for batch,target in enumerate([(1,1),(2,3)]):
        probability=0.
        for path in itertools.product(range(4),repeat=6):
            if collapse(path)==target:
                probability+=math.prod(float(probs[t,batch,c]) for t,c in enumerate(path))
        expected.append(-math.log(probability))
    assert np.allclose(actual.numpy(),expected,atol=2e-6),(actual.numpy(),expected)
    actual.mean().backward();gradient=float(x.grad[2,0,1]);eps=.001;values=[]
    for delta in [eps,-eps]:
        moved=logits.copy();moved[2,0,1]+=delta
        values.append(float(ctc(paddle.to_tensor(moved),labels,lengths,target_lengths).mean()))
    numerical=(values[0]-values[1])/(2*eps)
    assert math.isfinite(gradient) and abs(gradient-numerical)<.003,(gradient,numerical)
    incorrect=float(ctc(paddle.nn.functional.softmax(x.detach(),axis=-1),labels,lengths,target_lengths).mean())
    assert abs(incorrect-float(actual.mean()))>1e-4
    # A CPU depthwise-convolution, BatchNorm and LayerNorm backward probe.
    net=paddle.nn.Sequential(paddle.nn.Conv2D(3,3,3,padding=1,groups=3),paddle.nn.BatchNorm2D(3))
    z=paddle.randn([2,3,8,16]);loss=net(z).square().mean();loss.backward()
    assert all(bool(paddle.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None)
    norm=paddle.nn.LayerNorm(8);n=norm(paddle.randn([2,4,8])).square().mean();n.backward()
    assert bool(paddle.isfinite(norm.weight.grad).all())
    report=dict(paddle=paddle.__version__,device='cpu',ctc_shape=[6,2,4],label_dtype=str(labels.dtype),
        lengths_dtype=str(lengths.dtype),blank=0,contains_repeated_target='AA',
        exhaustive_ctc_losses=expected,paddle_ctc_losses=actual.numpy().tolist(),
        ctc_gradient=gradient,numerical_gradient=numerical,gradient_error=abs(gradient-numerical),
        redundant_softmax_changes_loss=True,depthwise_conv_bn_backward=True,layer_norm_backward=True,
        conclusion='Existing CPU operators are sufficient; preserve official raw-logit CTC/MultiLoss path.')
    root=Path(__file__).resolve().parents[1];(root/'reports/real-20261201/operator-checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
