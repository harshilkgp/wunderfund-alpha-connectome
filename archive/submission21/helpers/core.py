"""Broad original-data training of a bounded low-rank quadratic forecaster."""
from pathlib import Path
import os, sys, json, time, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
from torch import nn
from submission14.helpers.core import Encoder, Reader
from submission8.helpers.data import splits
from submission8.helpers.evaluate import moments, score

RUN = ROOT / 'runs/v21_quadratic'
RUN.mkdir(parents=True, exist_ok=True)
DIM = 664
RANK = 24


def event(phase, **extra):
    d = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             pid=os.getpid(), **extra)
    p = RUN / 'status.json'
    tmp = p.with_name('status.'+str(os.getpid())+'.tmp.json')
    tmp.write_text(json.dumps(d, indent=2))
    os.replace(tmp, p)
    if 'family' in extra and 'objective' in extra:
        target=RUN/('status_'+extra['family']+'_'+extra['objective']+'.json')
        tmp=target.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,target)
    print(json.dumps(d), flush=True)


def save(path, data):
    tmp = path.with_suffix('.tmp.pt')
    torch.save(data, tmp)
    os.replace(tmp, path)


class QuadraticNet(nn.Module):
    def __init__(self,normalization=None):
        super().__init__()
        if normalization is None:
            with np.load(RUN / 'normalizer.npz') as z:normalization={k:z[k].copy() for k in ('mean','std')}
        self.register_buffer('mean', torch.from_numpy(normalization['mean'].copy()))
        self.register_buffer('std', torch.from_numpy(normalization['std'].copy()))
        self.project = nn.Linear(DIM, RANK)
        self.readout = nn.Linear(RANK * 2, 2)
        self.skip = nn.Linear(DIM, 2, bias=False)
        self.dropout = nn.Dropout(.1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        nn.init.zeros_(self.skip.weight)

    def forward(self, features):
        z = ((features - self.mean) / self.std).clamp(-8, 8)
        h = torch.tanh(self.project(self.dropout(z)))
        # Signed and squared factors learn smooth first/second-order effects.
        q = torch.cat((h, h.square()), dim=-1)
        return self.skip(z) + self.readout(self.dropout(q))


class DistributionNet(nn.Module):
    """Predict a label distribution before taking its weighted-mean action."""
    def __init__(self,normalization=None):
        super().__init__()
        if normalization is None:
            with np.load(RUN / 'normalizer.npz') as z:normalization={k:z[k].copy() for k in ('mean','std')}
        self.register_buffer('mean', torch.from_numpy(normalization['mean'].copy()))
        self.register_buffer('std', torch.from_numpy(normalization['std'].copy()))
        self.register_buffer('centers', torch.linspace(-2,2,9))
        self.project = nn.Linear(DIM,RANK)
        self.readout = nn.Linear(RANK*2,18)
        self.dropout = nn.Dropout(.1)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    def logits(self,features):
        z=((features-self.mean)/self.std).clamp(-8,8)
        h=torch.tanh(self.project(self.dropout(z)))
        return self.readout(self.dropout(torch.cat((h,h.square()),dim=-1))).reshape(-1,2,9)

    def forward(self,features):
        return (torch.softmax(self.logits(features),dim=-1)*self.centers).sum(-1)


def make_net(family,normalization=None):
    return QuadraticNet(normalization) if family=='quadratic' else DistributionNet(normalization)


def candidates():
    result = {}
    for family in ('quadratic','distribution'):
        for objective in ('original', 'balanced', 'focused'):
            for epoch in (2, 4, 6, 8):
                path = RUN / f'{family}_{objective}_epoch_{epoch}.pt'
                if path.exists():
                    s = torch.load(path, map_location='cpu', weights_only=False)
                    result[f'{family}_{objective}_pass{epoch}_ema'] = s['ema']
    return result
