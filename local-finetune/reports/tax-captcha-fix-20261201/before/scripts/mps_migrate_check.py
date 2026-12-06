import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from mps_ocr import load_model,prepare_image,infer_rows,read_records,freeze_bn,synchronize,save_records
from ctc_tokens import encode_texts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import cv2
    train=read_records(a.data,'reviewed','train');val=read_records(a.data,'reviewed','val')
    model,chars=load_model(a.model,'cpu');images=np.stack([prepare_image(cv2.imread(str(a.data/r['image'])))[0] for r in train[:4]])
    model.eval()
    with torch.no_grad():cpu=model(torch.from_numpy(images)).last_hidden_state.numpy()
    model.to('mps')
    with torch.no_grad():gpu=model(torch.from_numpy(images).to('mps')).last_hidden_state.cpu().numpy()
    delta=float(np.max(np.abs(cpu-gpu)));assert np.allclose(cpu,gpu,atol=2e-4,rtol=2e-3),delta
    expected=['blank']+Path('local-finetune/vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt').read_text().splitlines()+[' ']
    assert chars==expected,'HF dictionary differs from Paddle dictionary'
    baseline={}
    for order in ['bgr','rgb']:
        rows,metric=infer_rows(model,chars,val,a.data,channel_order=order)
        baseline[order]=metric;save_records(a.output/(order+'-validation.jsonl'),rows)
    # Check a whole-model CTC gradient path rather than the model's softmax output.
    captured={};hook=model.head.head.register_forward_hook(lambda module,inputs,output:captured.update(logits=output))
    model.train();freeze_bn(model);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    before=model.head.head.weight.detach().clone();model(torch.from_numpy(images).to('mps'));logits=captured['logits']
    labels,lengths=encode_texts([r['text'] for r in train[:4]],chars)
    minimum=[len(l)+sum(x==y for x,y in zip(l,l[1:])) for l in labels];assert max(minimum)<=logits.shape[1]
    loss=torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),torch.tensor(sum(labels,[]),device='mps'),
        torch.tensor([logits.shape[1]]*len(labels)),torch.tensor(lengths),blank=0)
    loss.backward();gradients=[q.grad for q in model.parameters() if q.grad is not None]
    assert gradients and all(torch.isfinite(g).all().item() for g in gradients)
    optimizer.step();synchronize('mps');assert not torch.equal(before,model.head.head.weight.detach());hook.remove()
    checkpoint=a.output/'whole-model-probe.pt';torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict()),checkpoint)
    restored=torch.load(checkpoint,map_location='cpu',weights_only=False);assert set(restored['model'])==set(model.state_dict())
    report=dict(device='mps',cpu_mps_probability_max_abs_error=delta,dictionary_equal=True,baseline_validation=baseline,
        ctc_loss=float(loss.detach().cpu()),finite_gradient_tensors=len(gradients),classification_head_updated=True,
        whole_model_checkpoint_saved_and_cpu_loaded=True,checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        note='HF CTC-only model, fresh optimizer; not a converted Paddle NRTR+Adam checkpoint')
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
