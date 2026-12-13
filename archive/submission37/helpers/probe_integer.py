"""Check SIMD integer arithmetic, CPU fallback, and projection throughput."""
from pathlib import Path
import os,sys,time,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from submission37.helpers.integer_dot import dot_i8_i16,scalar_dot,LANES
from threadpoolctl import threadpool_limits
import psutil
RUN=ROOT/'runs/v37_integer_head';RUN.mkdir(exist_ok=True)


@njit
def integer_project(w,q,out):
    for j in range(len(out)):out[j]=dot_i8_i16(w,q,j*len(q),len(q))


@njit
def float_repeats(w,q,out,count):
    total=0.
    for _ in range(count):np.dot(w,q,out);total+=out[0]
    return total


@njit
def integer_repeats(w,q,out,count):
    total=0
    for _ in range(count):
        for j in range(len(out)):out[j]=dot_i8_i16(w,q,j*len(q),len(q))
        total+=out[0]
    return total


def main():
    threadpool_limits(1);p=psutil.Process();p.cpu_affinity([0 if 0 in p.cpu_affinity() else p.cpu_affinity()[0]])
    rng=np.random.default_rng(370624);w=rng.integers(-127,128,(64,928),dtype=np.int8);q=rng.integers(-1024,1025,928,dtype=np.int16);out=np.zeros(64,np.int32)
    integer_project(w.ravel(),q,out);reference=w.astype(np.int64)@q.astype(np.int64);np.testing.assert_array_equal(out,reference)
    for bound in (-127,127):
        ww=np.full((64,928),bound,np.int8);qq=np.full(928,1024,np.int16);integer_project(ww.ravel(),qq,out);np.testing.assert_array_equal(out,ww.astype(np.int64)@qq.astype(np.int64))
        assert scalar_dot(ww.ravel(),qq,0,928)==out[0]
    wf=np.asfortranarray(w.astype(np.float32));qf=q.astype(np.float32);of=np.zeros(64,np.float32)
    float_repeats(wf,qf,of,2);integer_repeats(w.ravel(),q,out,2);timings={}
    for name,fn,args in (('float',float_repeats,(wf,qf,of)),('integer',integer_repeats,(w.ravel(),q,out))):
        measured=[]
        for _ in range(3):
            start=time.perf_counter();fn(*args,10000);measured.append((time.perf_counter()-start)/10000*1e6)
        timings[name]=measured
    asm=integer_project.inspect_asm(integer_project.signatures[0]);assert 'pmaddwd' in asm
    report=dict(rows=64,columns=928,input_bound=1024,weight_bound=127,exact_int64_reference=True,scalar_fallback=True,simd_lanes=LANES,microseconds_per_projection=timings)
    (RUN/'integer_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
