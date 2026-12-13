"""Latent/order-flow boosting: disjoint fitting and frozen evaluation."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from submission7.helpers.tree_runtime import update_tree_features
RUN=ROOT/'runs/v13_boost';RUN.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'runs/v12_latent';DIM=760


def event(channel,phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    path=RUN/(channel+'_status.json');tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path)
    print(json.dumps(d),flush=True)


@njit(nogil=True)
def orderflow_features(x,rows):
    ema=np.empty((4,20),np.float64);history=np.empty((32,20),np.float32);first=np.empty(20,np.float32)
    current=np.empty(324,np.float32);result=np.empty((len(rows),324),np.float32);pos=0
    for step in range(len(x)):
        update_tree_features(x[step],step,ema,history,first,current)
        if pos<len(rows) and step==rows[pos]:result[pos]=current;pos+=1
    assert pos==len(rows)
    return result


def plan():return json.loads((OLD/'cache_plan.json').read_text())


def fingerprint():
    p=plan();return hashlib.sha256((p['fingerprint']+'latent436+orderflow324-stream-identical-v1').encode()).hexdigest()
