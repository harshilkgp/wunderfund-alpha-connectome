"""Compare the faster activations against the scored archive on a full stream."""
from pathlib import Path
import os
import sys
import json
import time
from types import SimpleNamespace
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import psutil
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v25_deep_residual'
stage=RUN/'activation_probe'
sys.path.insert(0,str(stage))
from solution import PredictionModel

threadpool_limits(1)
proc=psutil.Process()
proc.cpu_affinity([10 if 10 in proc.cpu_affinity() else proc.cpu_affinity()[0]])
with np.load(ROOT/'runs/v23_shallow_residual/isolation_inputs.npz') as z:
    x=z['x'];expected=z['expected']
start=time.perf_counter()
model=PredictionModel()
actual=np.zeros_like(expected)
for j,row in enumerate(x):
    p=model.predict(SimpleNamespace(seq_ix=251,step_in_seq=j,need_prediction=j>=99,state=row))
    if j>=99:actual[j]=p
cold=time.perf_counter()-start
error=abs(actual[99:]-expected[99:])
assert np.isfinite(actual).all()
assert np.quantile(error,.999)<3e-4,float(error.max())
timings=[]
for repeat in range(2):
    start=time.perf_counter()
    for j,row in enumerate(x):
        p=model.predict(SimpleNamespace(seq_ix=252+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
        if j>=99:np.testing.assert_array_equal(p,actual[j]) if j<150 else None
    timings.append((time.perf_counter()-start)/len(x)*1e6)
report=dict(rows=len(x),max_error=float(error.max()),quantile999_error=float(np.quantile(error,.999)),
            mean_error=float(error.mean()),us_per_row=timings,cold_stream_seconds=cold,
            status='Diagnostic concurrent timing; final candidate requires separate serial timing')
(RUN/'activation_probe.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
