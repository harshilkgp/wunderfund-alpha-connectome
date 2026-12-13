"""Distill the conditional expert correction into a CPU-cheap linear readout."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from submission16.helpers.core import Frozen,ConditionalHead,candidates as teacher_candidates,Reader
from submission18.helpers.core import candidates as curve_candidates,apply as map_apply
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v20_distilled';RUN.mkdir(exist_ok=True,parents=True)
C16=json.loads((ROOT/'runs/v16_conditional/frozen_selection.json').read_text())
C18=json.loads((ROOT/'runs/v18_monotonic/frozen_selection.json').read_text())
CURVE=curve_candidates()[C18['name']]


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def candidates():
    with np.load(RUN/'fits.npz') as z:return {str(name):dict(coef=z[f'coef_{i}'],mean=z['mean'],std=z['std']) for i,name in enumerate(z['names'])}


def apply(features,base,state,blend):
    z=np.clip((features-state['mean'])/state['std'],-8,8)
    delta=(z@state['coef'][:456]+state['coef'][456]).astype(np.float32)
    result=map_apply(base,CURVE,C18['blends']);result[:,1]=base[:,1]+np.float32(blend)*delta
    return result
