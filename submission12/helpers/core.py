"""Fuse frozen free-running GRU/CNN latent states with a new residual readout."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,time,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from submission8.helpers.data import Reader,features,normalizer
from submission8.helpers.model import TemporalNet
from submission8.helpers.evaluate import moments,score,calibrate
from submission11.helpers.core import JointNet,fixed_features
from submission11.helpers.evaluate import recurrent_session,numpy_head,gru_readout
from submission12.helpers.fast_features import cnn_features,fixed_features_at
from concurrent.futures import ThreadPoolExecutor
RUN=ROOT/'runs/v12_latent';BASE=ROOT/'submission9';DIM=436


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    RUN.mkdir(exist_ok=True,parents=True);path=RUN/'status.json';tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path)
    print(json.dumps(d),flush=True)


def save(path,state):
    tmp=path.with_suffix('.tmp.pt');torch.save(state,tmp)
    for attempt in range(10):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.3)


def latent_features(h0,h1,cnn,cnn_features,gru,tcn,a):
    return np.column_stack((h0,h1,cnn,cnn_features[:,224:336],np.clip(a,-6,6),a<-5,gru,tcn)).astype(np.float32)


class Extractor:
    def __init__(self):
        original=JointNet();original.eval();self.session=recurrent_session(original.export_grus());self.head=numpy_head(original)
        self.cnn=TemporalNet();self.cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)['model']);self.cnn.eval()
        self.norm=normalizer()
        with np.load(BASE/'legacy_weights.npz') as z:self.legacy={k:z[k] for k in z.files}
        self.pool=ThreadPoolExecutor(max_workers=1)
        with np.load(BASE/'stack.npz') as z:self.stack={k:z[k] for k in z.files}

    def extract(self,x,rows):
        torch.set_flush_denormal(True);f=cnn_features(x,self.norm['mean'],self.norm['std']);z=np.zeros((1,1,128),np.float32)
        def recurrent():
            torch.set_flush_denormal(True)
            return self.session.run(['h0','h1'],dict(x=x[:,None],s0=z,s1=z))
        future=self.pool.submit(recurrent);fixed=fixed_features_at(x,rows,self.legacy)
        with torch.no_grad():
            xx=torch.from_numpy(f[None]);h=torch.relu(self.cnn.embed(xx))
            for block,state in zip(self.cnn.blocks,self.cnn.initial(1)):h,_=block(h,state)
            latent=self.cnn.final_norm(h)
            tcn=(self.cnn.head(latent)+self.cnn.skip(xx)).numpy()[0,rows].copy();cn=latent.numpy()[0,rows].copy()
        h0,h1=future.result();h0=h0[rows,0,0];h1=h1[rows,0,0];gru=gru_readout(h1,fixed,self.head)
        raw=np.column_stack((gru,tcn))@self.stack['coef'].T+self.stack['bias'];base=calibrate(raw,self.stack)
        ff=latent_features(h0,h1,cn,f[rows],gru,tcn,x[rows,104:112])
        assert ff.shape==(len(rows),DIM) and np.isfinite(ff).all()
        return ff,base


class FusionNet(nn.Module):
    def __init__(self,norm=None):
        super().__init__()
        if norm is None:
            with np.load(RUN/'normalizer.npz') as z:norm={k:z[k] for k in z.files}
        self.register_buffer('mean',torch.from_numpy(norm['mean'].astype(np.float32)))
        self.register_buffer('std',torch.from_numpy(norm['std'].astype(np.float32)))
        self.l0=nn.Linear(DIM,64);self.l1=nn.Linear(64,32);self.l2=nn.Linear(32,2);self.skip=nn.Linear(DIM,2,bias=False)
        self.dropout=nn.Dropout(.1);nn.init.zeros_(self.l2.weight);nn.init.zeros_(self.l2.bias);nn.init.zeros_(self.skip.weight)

    def forward(self,x,base):
        z=((x-self.mean)/self.std).clamp(-8,8)
        h=self.dropout(torch.relu(self.l0(z)));h=self.dropout(torch.relu(self.l1(h)))
        return base+self.l2(h)+self.skip(z)


def candidates():
    result={}
    for epoch in range(1,9):
        s=torch.load(RUN/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)
        for source in ('model','ema'):result[f'pass{epoch}_{source}']=s[source]
    return result
