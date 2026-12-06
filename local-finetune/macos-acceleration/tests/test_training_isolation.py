import sys
import unittest
from pathlib import Path
import torch
from transformers.modeling_outputs import BaseModelOutputWithNoAttention
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__();self.drop=torch.nn.Dropout(0.25)
    def forward(self,x,**kwargs):
        return BaseModelOutputWithNoAttention(last_hidden_state=self.drop(x))

class TinyHead(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=TinyEncoder();self.head=torch.nn.Linear(8,5)
    def forward(self,x,**kwargs):
        return BaseModelOutputWithNoAttention(last_hidden_state=self.head(self.encoder(x).last_hidden_state).softmax(-1))

class TinyOCR(torch.nn.Module):
    def __init__(self):
        super().__init__();self.project=torch.nn.Linear(3,8);self.head=TinyHead()
    def forward(self,x):
        sequence=self.project(x.mean((2,3))).unsqueeze(1).expand(-1,40,-1)
        return self.head(sequence)

class TrainingIsolationTests(unittest.TestCase):
    def test_experiment_restores_weights_and_modes_and_dropout_is_fair(self):
        from experiment import train_experiment
        model=TinyOCR().eval();before={k:v.clone() for k,v in model.state_dict().items()}
        modes={name:module.training for name,module in model.named_modules()}
        rng=torch.random.get_rng_state().clone()
        result=train_experiment(model,'cpu',2,1)
        for key,value in before.items():
            self.assertTrue(torch.equal(value,model.state_dict()[key]),key+' changed by isolated experiment')
        self.assertEqual(modes,{name:module.training for name,module in model.named_modules()})
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        for name in ['custom_norm','raw_head_native','raw_head_custom','fused_adamw','raw_head_fused_adamw']:
            self.assertTrue(result[name]['parameter_parity'],name)
            self.assertTrue(result[name]['loss_parity'],name)
            self.assertTrue(result[name]['grad_norm_parity'],name)
        from experiment import TRAIN_VARIANTS
        reverse=train_experiment(model,'cpu',2,1,variants=[TRAIN_VARIANTS[-1],TRAIN_VARIANTS[0]])
        self.assertEqual(reverse['arm_order'],['raw_head_fused_adamw','original'])
        self.assertTrue(reverse['raw_head_fused_adamw']['parameter_parity'])
        self.assertTrue(reverse['raw_head_fused_adamw']['loss_parity'])
        for key,value in before.items():self.assertTrue(torch.equal(value,model.state_dict()[key]))

if __name__=='__main__':unittest.main()
