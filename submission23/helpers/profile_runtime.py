"""Locate inference cost before another implementation change."""
from pathlib import Path
import os,sys,time,json,importlib.util
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import psutil
from numba import njit,config
from threadpoolctl import threadpool_limits
threadpool_limits(1)
ROOT=Path(__file__).resolve().parents[2];stage=ROOT/'submission23';sys.path.insert(0,str(stage))
from solution import PredictionModel
from parent14 import head_advance,combine
from temporal_net import fused_advance as cnn_advance
from legacy_gru import fused_advance as gru_advance
from spectral_net import fused_advance as spectral_advance
from types import SimpleNamespace
psutil.Process().cpu_affinity([4])
with np.load(ROOT/'runs/v23_shallow_residual/isolation_inputs.npz') as z:x=z['x']
net=PredictionModel()
for j,row in enumerate(x[:100]):net.predict(SimpleNamespace(seq_ix=2301,step_in_seq=j,need_prediction=j>=99,state=row))
p=net.parent

@njit
def cnn(xs,state,weights):
    for j in range(len(xs)):cnn_advance(xs[j],j,state,weights)
@njit
def gru(xs,state,weights):
    for j in range(len(xs)):gru_advance(xs[j],state,weights)
@njit
def spectral(xs,state,weights):
    for j in range(len(xs)):spectral_advance(xs[j],j,state,weights)
@njit
def head(xs,n,f,base,state,weights,out):
    for j in range(len(xs)):head_advance(n,f,base,state,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],weights[6],weights[7],weights[8],weights[9],weights[10],weights[11],weights[12],weights[13],out)
@njit
def allrows(xs,kernel):
    for j in range(len(xs)):kernel.advance(xs[j],j)

jobs={'cnn':lambda xx:cnn(xx,p.cstate,p.base.new.weights),'gru':lambda xx:gru(xx,p.gstate,p.base.old.weights),
      'spectral':lambda xx:spectral(xx,p.sstate,p.spectral.weights),
      'head14':lambda xx:head(xx,p.spectral.n,p.spectral.f,p.base.output,p.hstate,p.weights,p.output),
      'fused_all':lambda xx:allrows(xx,net.kernel)}
report={'svml':config.USING_SVML,'us':{}}
for name,job in jobs.items():
    job(x[:1]);times=[]
    for repeat in range(2):
        start=time.perf_counter();job(x);times.append((time.perf_counter()-start)/len(x)*1e6)
    report['us'][name]=times
    print(json.dumps(dict(component=name,us=times)),flush=True)
(ROOT/'runs/v23_shallow_residual/component_timing.json').write_text(json.dumps(report,indent=2))
