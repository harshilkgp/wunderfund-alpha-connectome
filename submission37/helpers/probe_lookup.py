"""Check activation accuracy and throughput before whole-model deployment."""
from pathlib import Path
import os,sys,time,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from submission37.helpers.lookup_activations import fast_tanh,fast_sigmoid
import psutil
RUN=ROOT/'runs/v37_integer_head';RUN.mkdir(exist_ok=True)


@njit(fastmath={'contract','reassoc'})
def exact(x,a,b):
    for i in range(len(x)):
        a[i]=np.tanh(x[i]);b[i]=np.float32(1)/(np.float32(1)+np.exp(-x[i]))


@njit(fastmath={'contract','reassoc'})
def lookup(x,a,b):
    for i in range(len(x)):a[i]=fast_tanh(x[i]);b[i]=fast_sigmoid(x[i])


def main():
    p=psutil.Process();p.cpu_affinity([0 if 0 in p.cpu_affinity() else p.cpu_affinity()[0]])
    x=np.r_[np.linspace(-80,80,500001),np.linspace(-1e-4,1e-4,10001),np.random.default_rng(370625).normal(0,2,500000)].astype(np.float32)
    a=np.zeros_like(x);b=a.copy();c=a.copy();d=a.copy();exact(x,a,b);lookup(x,c,d)
    errors=[float(abs(a-c).max()),float(abs(b-d).max())];assert max(errors)<2e-7,errors
    timings={}
    for name,fn in (('exact',exact),('lookup',lookup)):
        measured=[]
        for _ in range(3):
            start=time.perf_counter();fn(x,a,b);measured.append((time.perf_counter()-start)/len(x)*1e9)
        timings[name]=measured
    report=dict(values=len(x),tanh_max_error=errors[0],sigmoid_max_error=errors[1],nanoseconds_per_tanh_plus_sigmoid=timings)
    (RUN/'lookup_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
