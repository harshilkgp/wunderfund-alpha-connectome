"""Every-row nonlinear readout of independent spectral memory and current input."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from submission10.helpers.model import SpectralNet
from submission10.helpers.data import Reader,features,normalizer
from submission8.helpers.evaluate import moments,score,calibrate
RUN=ROOT/'runs/v14_fast_head';RUN.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'runs/v12_latent';ENCODER=ROOT/'runs/v10_spectral/epoch_2.pt';DIM=664


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def save(path,data):
    tmp=path.with_suffix('.tmp.pt');torch.save(data,tmp);os.replace(tmp,path)


class Encoder:
    def __init__(self):
        state=torch.load(ENCODER,map_location='cpu',weights_only=False);self.config=state['config']
        assert self.config['channels']==96 and self.config['stride']==8
        self.net=SpectralNet(**self.config);self.net.load_state_dict(state['ema']);self.net.eval();self.norm=normalizer();self.latent=None
        def capture(module,args,out):self.latent=out.detach()
        self.hook=self.net.norm.register_forward_hook(capture)
    def extract(self,x,rows):
        f=features(x,self.norm)
        with torch.no_grad():self.net(torch.from_numpy(f[None]),return_states=False)
        return np.column_stack((self.latent.numpy()[0,rows//8],f[rows])).astype(np.float32)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        with np.load(RUN/'normalizer.npz') as z:
            self.register_buffer('mean',torch.from_numpy(z['mean'].copy()));self.register_buffer('std',torch.from_numpy(z['std'].copy()))
        self.current=nn.Linear(568,32);self.memory=nn.Linear(96,16);self.product=nn.Linear(32,16,bias=False)
        self.mix=nn.Linear(64,16);self.out=nn.Linear(16,2);self.skip=nn.Linear(DIM,2,bias=False);self.dropout=nn.Dropout(.1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias);nn.init.zeros_(self.skip.weight)
    def forward(self,f,base):
        z=(f-self.mean)/self.std
        current=torch.relu(self.current(z[:,96:]));memory=torch.tanh(self.memory(z[:,:96]))
        product=self.product(current)*memory
        hidden=self.dropout(torch.relu(self.mix(torch.cat((self.dropout(current),memory,product),dim=-1))))
        return base+self.out(hidden)+self.skip(z)


def candidates():
    result={}
    for objective in ('mse','orthogonal'):
        for epoch in range(1,9):
            d=torch.load(RUN/f'{objective}_epoch_{epoch}.pt',map_location='cpu',weights_only=False)
            for key in ('model','ema'):result[f'{objective}_pass{epoch}_{key}']=d[key]
    return result
