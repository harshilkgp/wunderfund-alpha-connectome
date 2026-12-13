"""Adapt the existing CNN's final causal block and its forecast readout."""
from pathlib import Path
import os,sys,json,time,copy,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from submission28.helpers.core import Adapter as Readouts,atomic_replace,Reader
from submission8.helpers.model import TemporalNet
from submission8.helpers.data import normalizer
from submission12.helpers.fast_features import cnn_features
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v29_cnn_adapt';RUN.mkdir(exist_ok=True,parents=True)
CACHE=RUN/'fit_sequences';CACHE.mkdir(exist_ok=True)
BASE=ROOT/'runs/v28_memory_adapt'


def event(phase,**extra):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    path=RUN/'status.json';tmp=path.with_name(f'status.{os.getpid()}.tmp.json')
    tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,path,False);print(json.dumps(d),flush=True)


def cnn():
    net=TemporalNet();state=torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(state['model']);net.eval();return net


class Adapter(nn.Module):
    def __init__(self,mode='backbone'):
        super().__init__();self.mode=mode;net=cnn()
        self.block=copy.deepcopy(net.blocks[-1]);self.norm=copy.deepcopy(net.final_norm)
        self.head=copy.deepcopy(net.head);self.skip=copy.deepcopy(net.skip);self.decoder=Readouts('readout')
        for p in self.decoder.parameters():p.requires_grad_(False)
        if mode=='joint':
            for module in (self.decoder.head,self.decoder.neural):
                for p in module.parameters():p.requires_grad_(True)
        self.block.dropout.p=0.
        with np.load(ROOT/'submission26/stack.npz') as z:
            self.register_buffer('cnn_coef',torch.from_numpy(z['coef'][:,2:].copy()))
            self.register_buffer('scales',torch.from_numpy(z['scales'].copy()))
            self.register_buffer('powers',torch.from_numpy(z['powers'].copy()))
    def train(self,mode=True):
        super().train(mode)
        if self.mode=='backbone':self.decoder.eval()
        return self
    def new_base(self,base9,pred,old):
        raw=torch.sign(base9)*(base9.abs()/self.scales).pow(1/self.powers)
        raw=raw+(pred-old)@self.cnn_coef.T
        return self.scales*torch.sign(raw)*raw.abs().clamp_min(1e-8).pow(self.powers)
    def pieces(self,items):
        # Frozen upstream activations make the last dilated convolution local
        # to two cached rows. Preserve the zero state before the delayed tap.
        h=torch.cat([d['h5'][d['rows']] for d in items])
        delayed=torch.cat([d['h5'][(d['rows']-self.block.dilation).clamp_min(0)] for d in items])
        available=torch.cat([d['rows']>=self.block.dilation for d in items])
        prior=self.block.norm(delayed)*available[:,None]
        joined=torch.cat((prior,self.block.norm(h)),dim=-1)
        weight=torch.cat((self.block.conv.weight[:,:,0],self.block.conv.weight[:,:,1]),dim=-1)
        a,b=torch.nn.functional.linear(joined,weight,self.block.conv.bias).chunk(2,dim=-1)
        n=self.norm(h+.5*torch.tanh(a)*torch.sigmoid(b))
        current=torch.cat([d['cnn_current'] for d in items])
        pred=self.head(n)+self.skip(current)
        base9=torch.cat([d['base9'] for d in items]);old=torch.cat([d['cnn_old'] for d in items])
        newbase=self.new_base(base9,pred,old)
        return self.decoder.pieces(torch.cat([d['n'] for d in items]),torch.cat([d['current'] for d in items]),
                                   torch.cat([d['hidden'] for d in items]),newbase)
    def batch(self,items):
        p14,z,q,linear,delta=self.pieces(items)
        tree0=torch.cat([d['tree0'] for d in items])
        return torch.stack((p14[:,0]+.25*(linear[:,0]+tree0),p14[:,1]+.25*delta[:,1]),dim=-1)


class FrozenCNN:
    def __init__(self):self.net=cnn();self.normalizer=normalizer()
    def extract(self,x,rows):
        f=cnn_features(x,self.normalizer['mean'],self.normalizer['std'])
        with torch.no_grad():
            xx=torch.from_numpy(f[None]);h=torch.relu(self.net.embed(xx))
            states=self.net.initial(1)
            for block,state in zip(self.net.blocks[:-1],states[:-1]):h,_=block(h,state)
            h5=h.numpy()[0].copy();h,_=self.net.blocks[-1](h,states[-1])
            pred=self.net.head(self.net.final_norm(h))[0,rows]+self.net.skip(xx)[0,rows]
        return dict(h5=h5,cnn_current=f[rows].copy(),cnn_old=pred.numpy().copy())


def read(record):
    name=f"{record['source']}_{record['group']:05d}.npz"
    with np.load(BASE/'fit_sequences'/name) as z:d={k:torch.from_numpy(z[k].copy()) for k in z.files if k!='h3'}
    with np.load(CACHE/name) as z:d.update({k:torch.from_numpy(z[k].copy()) for k in z.files})
    return d
