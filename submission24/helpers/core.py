"""Conditional-moment ratio correction, with four cheap linear outputs."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from torch.nn import functional as F
from submission22.helpers.core import atomic_replace,pack,Reader
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v24_moment_ratio';RUN.mkdir(exist_ok=True,parents=True)
OLD=ROOT/'runs/v22_state_residual';DATA=ROOT/'runs/v21_quadratic';DIM=922


def event(phase,**extra):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name('status.'+str(os.getpid())+'.tmp.json')
    try:tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False)
    except PermissionError:pass
    print(json.dumps(d),flush=True)


class MomentHead:
    def load_state_dict(self,state):
        self.mean=state['mean'];self.std=state['std'];self.coef=state['coef'];self.floor=float(state['floor'][0]);return self
    def eval(self):return self
    def __call__(self,features):
        z=((features-self.mean)/self.std).clamp(-8,8)
        m=F.linear(z,self.coef[:,:DIM],self.coef[:,DIM])
        delta=m[:,:2]/m[:,2:].clamp_min(self.floor)
        return torch.where(features[:,-2:].abs()<2,delta,torch.zeros_like(delta))


def make_net(family):
    assert family=='moment',family
    return MomentHead()


def candidates():
    with np.load(OLD/'fit_normalizer.npz') as z:mean=z['mean'];std=z['std']
    result={}
    with np.load(RUN/'fits.npz') as z:
        for name in z['names']:
            name=str(name)
            result[name]=dict(mean=torch.from_numpy(mean.copy()),std=torch.from_numpy(std.copy()),
                              coef=torch.from_numpy(z[name].copy()),floor=torch.tensor([.15],dtype=torch.float32))
    return result
