"""Train-only monotonic calibration of frozen model15 forecasts."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v18_monotonic';RUN.mkdir(exist_ok=True,parents=True)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def candidates():
    with np.load(RUN/'curves.npz') as z:
        return {str(name):dict(x=z[f'x_{i}'],y=z[f'y_{i}']) for i,name in enumerate(z['names'])}


def apply(base,curve,blends):
    mapped=np.column_stack([np.interp(base[:,k],curve['x'][k],curve['y'][k]) for k in range(2)]).astype(np.float32)
    return (base+np.asarray(blends,np.float32)*(mapped-base)).astype(np.float32)
