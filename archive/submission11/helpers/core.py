"""Jointly learn both GRU layers and an input-conditioned ensemble correction."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from submission9.helpers.core import RecurrentModel,reorder,WARM,STEPS,fixed_features,upper_session,encode_lower
RUN=ROOT/'runs/v11_joint'
BASE=ROOT/'submission9'
OLD_CACHE=ROOT/'runs/v9_recurrent/train_cache'


def weights():
    with np.load(BASE/'legacy_weights.npz') as z:return {k:z[k].copy() for k in z.files}


class JointNet(nn.Module):
    def __init__(self):
        super().__init__();w=weights()
        self.backbone=RecurrentModel(w)
        self.lower=nn.GRU(112,128,batch_first=True)
        with torch.no_grad():
            for name,value in [('weight_ih_l0',w['w0']),('weight_hh_l0',w['r0']),
                               ('bias_ih_l0',w['b0'][:384]),('bias_hh_l0',w['b0'][384:])]:
                getattr(self.lower,name).copy_(torch.from_numpy(reorder(value)))
        with np.load(BASE/'stack.npz') as z:
            self.register_buffer('combine_weight',torch.from_numpy(z['coef'].copy()))
            self.register_buffer('combine_bias',torch.from_numpy(z['bias'].copy()))
        self.adapt=nn.Sequential(nn.Linear(266,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,2))
        nn.init.zeros_(self.adapt[-1].weight);nn.init.zeros_(self.adapt[-1].bias)

    def warm(self,x,states):
        h0,s0=self.lower(x,states[0])
        _,s1=self.backbone.upper(h0,states[1])
        return s0,s1

    def readout(self,h0,h1,fixed,tcn):
        raw_gru=self.backbone.readout(h1,fixed)
        combined=F.linear(torch.cat((raw_gru,tcn),dim=-1),self.combine_weight,self.combine_bias)
        # Current/past recurrent states, observed regime inputs and the frozen
        # causal CNN forecast condition the nonlinear correction.
        context=torch.cat((h0,h1,fixed[...,66:74],tcn),dim=-1)
        return combined+self.adapt(context)

    def forward(self,x,states,fixed,tcn):
        h0,s0=self.lower(x,states[0]);h1,s1=self.backbone.upper(h0,states[1])
        return self.readout(h0,h1,fixed,tcn),(s0,s1)

    def export_grus(self):
        result=self.backbone.export_weights()
        result['w0']=reorder(self.lower.weight_ih_l0.detach().numpy())
        result['r0']=reorder(self.lower.weight_hh_l0.detach().numpy())
        result['b0']=np.r_[reorder(self.lower.bias_ih_l0.detach().numpy()),reorder(self.lower.bias_hh_l0.detach().numpy())]
        return result


def optimizer(model,lr=3e-5):
    recurrent=list(model.lower.parameters())+list(model.backbone.upper.parameters())
    return torch.optim.AdamW([dict(params=recurrent,lr=lr,weight_decay=1e-4),
                             dict(params=model.adapt.parameters(),lr=2e-4,weight_decay=1e-3)])
