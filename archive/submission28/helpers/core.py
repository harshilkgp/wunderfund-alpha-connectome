"""Adapt the last spectral memory layer and existing readouts, at fixed size."""
from pathlib import Path
import os,sys,json,time,copy,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from submission10.helpers.model import SpectralNet
from submission10.helpers.data import features,normalizer,Reader,splits
from submission14.helpers.core import Head as Head14
from submission22.helpers.core import old_head,pack,atomic_replace
from submission23.helpers.core import fixed
from submission26.helpers.core import Head as Head26
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v28_memory_adapt';RUN.mkdir(parents=True,exist_ok=True)
CACHE=RUN/'fit_sequences';CACHE.mkdir(exist_ok=True)
SOURCE=ROOT/'runs/v10_spectral/epoch_2.pt'


def event(phase,**extra):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name(f'status.{os.getpid()}.tmp.json')
    tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


def spectral():
    state=torch.load(SOURCE,map_location='cpu',weights_only=False)
    net=SpectralNet(**state['config']);net.load_state_dict(state['ema']);net.eval();return net


def head26():
    net=Head26();state=torch.load(ROOT/'runs/v26_dense_neural/epoch_3.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(state['ema']);net.eval();return net


class Adapter(nn.Module):
    def __init__(self,mode='memory'):
        super().__init__();original=spectral()
        self.block=copy.deepcopy(original.blocks[-1]);self.norm=copy.deepcopy(original.norm)
        self.head=old_head();self.neural=head26();self.mode=mode
        mean,std,coef=fixed()
        self.register_buffer('mean',torch.from_numpy(mean.copy()))
        self.register_buffer('std',torch.from_numpy(std.copy()))
        self.register_buffer('coef',torch.from_numpy(coef.copy()))
        self.register_buffer('scales',torch.tensor([1.5,1.25]))
        self.register_buffer('head_alpha',torch.tensor([.25,.125]))
        for name,p in self.block.named_parameters():
            p.requires_grad_(mode!='readout' and (mode=='dynamics' or not any(v in name for v in ('log_dt','log_decay','frequency'))))
        for p in self.norm.parameters():p.requires_grad_(mode!='readout')
        if mode in ('temporal','dynamics'):
            for module in (self.head,self.neural):
                for p in module.parameters():p.requires_grad_(False)
        # Dropout on full recurrent activations is disabled during adaptation;
        # the existing readouts retain their own stochastic regularization.
        self.block.dropout.p=0.
    def train(self,mode=True):
        super().train(mode)
        if self.mode in ('temporal','dynamics'):self.head.eval();self.neural.eval()
        return self
    def latent(self,h3,rows):
        h,_=self.block(h3,need_final=False)
        return self.norm(h)[0,rows//8]
    def forward(self,d):
        if self.mode=='readout':n=d['n']
        else:n=self.latent(d['h3'][None],d['rows'])
        return self.predict_rows(n,d['current'],d['hidden'],d['base9'],d['tree0'])
    def predict_rows(self,n,current,hidden,base9,tree0):
        p14,z,q,linear,nn_delta=self.pieces(n,current,hidden,base9)
        return torch.stack((p14[:,0]+.25*(linear[:,0]+tree0),p14[:,1]+.25*nn_delta[:,1]),dim=-1)
    def pieces(self,n,current,hidden,base9):
        f=torch.cat((n,current),dim=-1)
        p14=self.head(f,base9)
        p14=(base9+self.head_alpha*(p14-base9))*self.scales
        packed=torch.cat((f,hidden,p14),dim=-1)
        z=((packed-self.mean)/self.std).clamp(-8,8)
        rounded=torch.round(z*128)/128
        q=z+(rounded-z).detach()
        linear=torch.nn.functional.linear(z,self.coef[:,:922],self.coef[:,922])
        nn_delta=self.neural(q)
        return p14,z,q,linear,nn_delta
    def batch(self,items):
        if self.mode=='readout':n=torch.cat([d['n'] for d in items])
        else:
            h,_=self.block(torch.stack([d['h3'] for d in items]),need_final=False)
            h=self.norm(h)
            n=torch.cat([h[i,d['rows']//8] for i,d in enumerate(items)])
        return self.predict_rows(n,*[torch.cat([d[k] for d in items]) for k in ('current','hidden','base9','tree0')])
