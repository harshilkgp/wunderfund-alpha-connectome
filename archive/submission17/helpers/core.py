"""Full-batch clipped-WP refit of the frozen spectral decoder's final readout."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from submission16.helpers.core import PARENT,parent_head,fast_features,Encoder,Reader
from submission11.helpers.core import JointNet
from submission11.helpers.evaluate import numpy_head
from submission8.helpers.evaluate import moments,score,calibrate
RUN=ROOT/'runs/v17_metric_readout';RUN.mkdir(exist_ok=True,parents=True)
ALPHA=np.asarray([v['blend'] for v in PARENT['targets']],np.float32)
CALIB=dict(scales=[v['scale'] for v in PARENT['targets']],powers=[v['power'] for v in PARENT['targets']])


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def numpy_apply(basis,prior,coef,blend):
    delta=basis[:,16:18]+np.asarray(blend,np.float32)*(basis@coef[:,:18].T+coef[:,18])
    return calibrate((prior+ALPHA*delta).astype(np.float32),CALIB)


def folded_head(coef,blend,mean,std):
    head=parent_head();q=np.asarray(blend)[:,None]*coef[:,:18]/std[None]
    bias=np.asarray(blend)*coef[:,18]-q@mean
    transform=np.eye(2)+q[:,16:18]
    with torch.no_grad():
        ow=head.out.weight.numpy().copy();ob=head.out.bias.numpy().copy();sw=head.skip.weight.numpy().copy()
        head.out.weight.copy_(torch.from_numpy((transform@ow+q[:,:16]).astype(np.float32)))
        head.out.bias.copy_(torch.from_numpy((transform@ob+bias).astype(np.float32)))
        head.skip.weight.copy_(torch.from_numpy((transform@sw).astype(np.float32)))
    return head


def decoded_candidate(state):
    """Return coefficients operating on unnormalized18features, for cache use."""
    coef=state['coef'].copy();coef[:,:18]/=state['std'][None];coef[:,18]-=coef[:,:18]@state['mean']
    return coef.astype(np.float32)


def candidates():
    with np.load(RUN/'fits.npz') as z:
        mean=z['mean'];std=z['std'];return {str(name):dict(coef=z[f'coef_{i}'],mean=mean,std=std) for i,name in enumerate(z['names'])}
