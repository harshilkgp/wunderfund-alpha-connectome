"""Shallow nonlinear corrections after the analytic broad-data readout."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
import lightgbm as lgb
from submission22.helpers.core import atomic_replace,pack,Reader
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v23_shallow_residual';RUN.mkdir(exist_ok=True,parents=True)
OLD=ROOT/'runs/v22_state_residual';DATA=ROOT/'runs/v21_quadratic';DIM=922


def event(phase,**extra):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name('status.'+str(os.getpid())+'.tmp.json')
    try:tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False)
    except PermissionError:pass
    print(json.dumps(d),flush=True)


def fixed():
    with np.load(OLD/'fit_normalizer.npz') as z:mean=z['mean'].copy();std=z['std'].copy()
    with np.load(OLD/'linear_fits.npz') as z:coef=z['linear_focused_ridge0.001'].copy()
    return mean,std,coef


def quantize(z):return (np.rint(z*np.float32(128))*np.float32(1/128)).astype(np.float32)


class TreeHead:
    def load_state_dict(self,state):
        self.mean=state['mean'].numpy();self.std=state['std'].numpy();self.coef=state['coef'].numpy();self.trees=int(state['trees'][0])
        self.models=[lgb.Booster(model_str=state[f'model{k}'].numpy().tobytes().decode()) for k in (0,1)]
        return self
    def eval(self):return self
    def __call__(self,features):
        f=features.detach().numpy();z=np.clip((f-self.mean)/self.std,-8,8)
        linear=(z@self.coef[:,:DIM].T+self.coef[:,DIM]).astype(np.float32);q=quantize(z)
        tree=np.column_stack([m.predict(q,num_iteration=self.trees,num_threads=1) for m in self.models])
        return torch.from_numpy((linear.astype(np.float64)+tree).astype(np.float32))


def make_net(family):
    assert family=='tree',family
    return TreeHead()


def candidates():
    mean,std,coef=fixed();texts=[(RUN/f'target{k}.txt').read_bytes() for k in (0,1)]
    result={}
    for trees in (16,32,64):
        s={key:torch.from_numpy(v.copy()) for key,v in dict(mean=mean,std=std,coef=coef).items()}
        s['trees']=torch.tensor([trees],dtype=torch.int64)
        for k,text in enumerate(texts):s[f'model{k}']=torch.from_numpy(np.frombuffer(text,np.uint8).copy())
        result[f'tree_focused_{trees}']=s
    return result
