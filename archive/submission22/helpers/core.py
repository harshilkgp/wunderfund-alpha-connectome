"""Broad-data residual learning on the public model's own hidden states."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from torch import nn
from submission14.helpers.core import Reader,Head as OldHead
from submission14.helpers.evaluate import apply as apply14
from submission12.helpers.core import Extractor
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v22_state_residual';RUN.mkdir(exist_ok=True,parents=True)
DATA=ROOT/'runs/v21_quadratic';DIM=922;RANK=16
C14=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text())


def atomic_replace(source,destination,critical=True):
    for attempt in range(30):
        try:
            os.replace(source,destination);return True
        except PermissionError:
            if attempt==29:
                if critical:raise
                return False
            time.sleep(.05*(1+attempt%4))


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    p=RUN/'status.json';tmp=p.with_name('status.'+str(os.getpid())+'.tmp.json')
    # Windows readers/antivirus can briefly lock a progress snapshot. This
    # noncritical notification must never discard an expensive completed batch.
    try:
        tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,critical=False)
    except PermissionError:pass
    print(json.dumps(d),flush=True)


def save(path,data):
    tmp=path.with_suffix('.tmp.pt');torch.save(data,tmp);atomic_replace(tmp,path)


def old_head():
    m=OldHead();s=torch.load(ROOT/'runs/v14_fast_head/orthogonal_epoch_5.pt',map_location='cpu',weights_only=False)
    m.load_state_dict(s['ema']);m.eval();return m


def pack(f,h,base):
    result=np.column_stack((f,h[:,:256],base)).astype(np.float32)
    assert result.shape==(len(f),DIM) and np.isfinite(result).all()
    return result


class Head(nn.Module):
    def __init__(self,normalization=None,rank=RANK):
        super().__init__()
        if normalization is None:
            path=RUN/'fit_normalizer.npz'
            if not path.exists():path=RUN/'normalizer.npz'
            with np.load(path) as z:normalization={k:z[k].copy() for k in ('mean','std')}
        self.register_buffer('mean',torch.from_numpy(normalization['mean'].copy()))
        self.register_buffer('std',torch.from_numpy(normalization['std'].copy()))
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Initializing zero-element tensors is a no-op')
            self.project=nn.Linear(DIM,rank);self.readout=nn.Linear(rank*2,2)
        self.skip=nn.Linear(DIM,2,bias=False);self.dropout=nn.Dropout(.1)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias);nn.init.zeros_(self.skip.weight)
    def forward(self,x):
        z=((x-self.mean)/self.std).clamp(-8,8)
        h=torch.tanh(self.project(self.dropout(z)))
        return self.skip(z)+self.readout(self.dropout(torch.cat((h,h.square()),dim=-1)))


def make_net(family):
    assert family in ('residual','linear'),family
    return Head(rank=0 if family=='linear' else RANK)


def candidates():
    result={}
    for obj in ('original','focused'):
        for epoch in (1,2,4):
            p=RUN/f'{obj}_epoch_{epoch}.pt'
            if p.exists():result[f'residual_{obj}_pass{epoch}_ema']=torch.load(p,map_location='cpu',weights_only=False)['ema']
    path=RUN/'linear_fits.npz'
    if path.exists():
        with np.load(path) as z:
            for name in z['names']:
                name=str(name);coef=z[name];m=Head(rank=0)
                with torch.no_grad():
                    m.skip.weight.copy_(torch.from_numpy(coef[:,:DIM].copy()))
                    m.readout.bias.copy_(torch.from_numpy(coef[:,DIM].copy()))
                result[name]=m.state_dict()
    return result
