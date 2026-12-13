"""Verify and time the direct entry against the unchanged native model."""
from pathlib import Path
from types import SimpleNamespace
import sys,os,time,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'submission20'))
import numpy as np,psutil
from threadpoolctl import threadpool_limits
from solution import PredictionModel
from submission20.helpers.fast_entry import bind
threadpool_limits(1);process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([4 if 4 in allowed else allowed[0]])
with np.load(ROOT/'runs/v20_distilled/isolation_inputs.npz') as z:x=z['x']


class Proxy:
    def __init__(self,kernel):self.owner=kernel;self.callback,self.direct,self.context,self.address=bind(kernel)
    def advance(self,x,step):
        if self.direct(x.ctypes.data,step,self.address)!=1:raise RuntimeError('Native callback failed')


try:
    slow=PredictionModel();fast=PredictionModel();fast.kernel=Proxy(fast.kernel);nets=dict(original=slow,direct=fast);results={};timing={k:[] for k in nets}
    for name,net in nets.items():
        for j,row in enumerate(x[:100]):net.predict(SimpleNamespace(seq_ix=1,step_in_seq=j,need_prediction=j>=99,state=row))
    for repeat in range(3):
        for name in list(nets)[::(-1 if repeat%2 else 1)]:
            out=np.zeros((len(x),2),np.float32);start=time.perf_counter()
            for j,row in enumerate(x):
                p=nets[name].predict(SimpleNamespace(seq_ix=100+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
                if j>=99:out[j]=p
            timing[name].append((time.perf_counter()-start)/len(x)*1e6);results[name]=out
    np.testing.assert_array_equal(results['original'],results['direct'])
    report=dict(rows=len(x),bit_exact=True,timing_us=timing,median_us={k:float(np.median(v)) for k,v in timing.items()})
    (ROOT/'runs/v20_distilled/direct_entry_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:process.cpu_affinity(allowed)
