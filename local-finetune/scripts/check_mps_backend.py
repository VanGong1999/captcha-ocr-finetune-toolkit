"""Hardware/backend probe only; does not claim Paddle checkpoints run on MPS."""
import json
import time
from pathlib import Path
import torch


if __name__ == '__main__':
    torch.manual_seed(20261201)
    report=dict(torch=torch.__version__,mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available(),
        scope='PyTorch MPS convolution + CTC forward/backward probe, not a migrated PP-OCR training pipeline')
    if report['mps_available']:
        device=torch.device('mps');model=torch.nn.Conv2d(3,8,3,padding=1).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=1e-3);x=torch.randn(2,3,16,32,device=device)
        before=model.weight.detach().clone();loss=model(x).square().mean();loss.backward()
        assert torch.isfinite(model.weight.grad).all().item();opt.step();torch.mps.synchronize()
        report['conv_device']=str(model.weight.device);report['conv_loss']=loss.item()
        report['conv_weights_updated']=not torch.equal(before,model.weight.detach())
        logits=torch.randn(6,2,4,device=device,requires_grad=True)
        targets=torch.tensor([[1,1],[2,3]],dtype=torch.long,device=device)
        try:
            ctc=torch.nn.functional.ctc_loss(logits.log_softmax(2),targets,
                torch.tensor([6,6],dtype=torch.long),torch.tensor([2,2],dtype=torch.long),blank=0)
            ctc.backward();torch.mps.synchronize()
            report['ctc_device']=str(ctc.device);report['ctc_loss']=ctc.item()
            report['ctc_gradient_finite']=torch.isfinite(logits.grad).all().item()
        except Exception as error:
            report['ctc_error']=str(error)
    root=Path(__file__).resolve().parents[1];(root/'reports/real-20261201/mps-backend-probe.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
