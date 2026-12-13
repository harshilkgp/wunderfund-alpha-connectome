"""Quadratic interactions of the confirmed readout's32learned hidden units."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
import lightgbm as lgb
from submission28.helpers.core import head26,atomic_replace
from submission25.helpers.numeric import heaps,predict_selected
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v31_hidden_cross';RUN.mkdir(parents=True,exist_ok=True)
CACHE=ROOT/'runs/v25_deep_residual/dense_fit';FEATURES=ROOT/'runs/v25_deep_residual/features'
RIDGES=(.0001,.001,.01,.1,1.)
BLENDS=(.125,.25,.5,1.)
UPPER=np.triu_indices(32)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


def hidden(net,q):
    with torch.no_grad():
        x=torch.from_numpy(q.astype(np.float32)/128);h=torch.tanh(net.project(x))
        pred=net.skip(x)+net.out(torch.cat((h,h.square()),dim=-1))
    return h.numpy(),pred.numpy()


def apply(ref,h,weights,blend):
    q=weights['quadratic'];linear=weights['linear'];bias=weights['bias']
    delta=np.sum(h*(h@q.T),axis=1)+h@linear+bias
    p=ref.copy();p[:,1]+=np.float32(blend)*delta.astype(np.float32);return p


def weights():
    result={}
    for ridge in RIDGES:
        with np.load(RUN/f'ridge{ridge:g}.npz') as z:result[f'ridge{ridge:g}']={k:z[k] for k in z.files}
    return result


class Forecast:
    def __init__(self):
        self.net=head26();models=[lgb.Booster(model_file=str(ROOT/f'runs/v23_shallow_residual/target{k}.txt')) for k in (0,1)]
        self.trees=heaps(models,64)
    def features(self,d):
        h,p=hidden(self.net,d['q']);old=predict_selected(d['q'],d['linear'],*self.trees,np.array([64,0],np.int64))
        ref=d['base']+.25*np.column_stack((old[:,0],p[:,1]));return ref.astype(np.float32),h
