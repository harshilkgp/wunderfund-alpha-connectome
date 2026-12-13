"""Causal filtering of the confirmed public23 model's complete forecast stream."""
from pathlib import Path
import os,sys,json,time,hashlib,zipfile,importlib.util
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from submission8.helpers.data import Reader
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v27_forecast_filter';RUN.mkdir(exist_ok=True,parents=True)
SPANS=(2,4,8,16,32,64,128)
MIXES=(-1.,-.5,0.,.25,.5,.75,1.)


def event(phase,**extra):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name(f'status.{os.getpid()}.tmp.json')
    tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def parent_class():
    stage=RUN/'parent23';stage.mkdir(exist_ok=True)
    archive=ROOT/'submission7.zip'
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest=='2a5733eed4a22a7586b01de827fb29c5ff158eb626ee90ea096bee44d0cc9805'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')) and not (stage/name).exists():(stage/name).write_bytes(z.read(name))
    sys.path.insert(0,str(stage))
    spec=importlib.util.spec_from_file_location('frozen27_parent23',stage/'solution.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.PredictionModel


def reset(model,x):
    p=model.parent;p.base.new.history.fill(0)
    g=p.base.old;g.h0.fill(0);g.h1.fill(0);g.ema[:]=np.clip(x,-6,6);g.extra[:]=g.weights[8]@g.ema[0]
    p.spectral.sr.fill(0);p.spectral.si.fill(0)


@njit(nogil=True)
def rollout(x,kernel):
    out=np.empty((len(x),2),np.float32)
    for j in range(len(x)):
        kernel.advance(x[j],j);out[j]=kernel.result
    return out


@njit(nogil=True)
def smooth(pred,spans):
    out=np.empty((len(spans),len(pred),2),np.float32)
    for si in range(len(spans)):
        alpha=2./(spans[si]+1.)
        for k in range(2):
            value=np.float64(pred[0,k])
            for j in range(len(pred)):
                value=alpha*np.float64(pred[j,k])+(1-alpha)*value
                out[si,j,k]=np.float32(value)
    return out
