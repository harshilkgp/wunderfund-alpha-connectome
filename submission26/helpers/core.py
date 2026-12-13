"""Compact nonlinear correction fitted to the dense scoring population."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from submission25.helpers.core import fixed,atomic_replace,DIM,DATA,OLD
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v26_dense_neural';RUN.mkdir(parents=True,exist_ok=True)
CACHE=ROOT/'runs/v25_deep_residual/dense_fit'
BLENDS=(0.,.125,.25,.5,.75,1.)


def event(phase,**extra):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    path=RUN/'status.json';tmp=path.with_name(f'status.{os.getpid()}.tmp.json')
    tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,path,False)
    print(json.dumps(d),flush=True)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(DIM,32)
        self.out=nn.Linear(64,2)
        self.skip=nn.Linear(DIM,2)
        self.dropout=nn.Dropout(.1)
        mean,std,coef=fixed()
        with torch.no_grad():
            self.skip.weight.copy_(torch.from_numpy(coef[:,:DIM].copy()))
            self.skip.bias.copy_(torch.from_numpy(coef[:,DIM].copy()))
            self.out.weight.zero_();self.out.bias.zero_()
    def forward(self,z):
        h=torch.tanh(self.project(self.dropout(z)))
        return self.skip(z)+self.out(self.dropout(torch.cat((h,h.square()),dim=-1)))


def models():
    result={}
    for epoch in (1,2,3,4):
        state=torch.load(RUN/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)
        net=Head();net.load_state_dict(state['ema']);net.eval();result[epoch]=net
    return result
