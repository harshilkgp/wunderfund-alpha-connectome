"""Measure parent15 and conditional addition on identical state arrays and CPU."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
threadpool_limits(1)
ROOT=Path(__file__).resolve().parents[2];stage=ROOT/'submission19';sys.path.insert(0,str(stage))
from solution import PredictionModel,conditional_advance
from numba import njit
process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
with np.load(ROOT/'runs/v19_complementary/isolation_inputs.npz') as z:x=z['x']


@njit
def head_loop(count,row,kernel):
    for j in range(count):
        conditional_advance(row,kernel.cnn,kernel.gru,kernel.spectral,kernel.head,kernel.weights,kernel.base,kernel.state,*kernel.condition,kernel.result)


try:
    net=PredictionModel();models={'selected19':net,'identical_parent15':net.parent};timing={k:[] for k in models}
    for name,model in models.items():
        for j,row in enumerate(x[:100]):model.predict(SimpleNamespace(seq_ix=1,step_in_seq=j,need_prediction=j>=99,state=row))
    for repeat in range(3):
        for name in list(models)[::(-1 if repeat%2 else 1)]:
            start=time.perf_counter()
            for j,row in enumerate(x):models[name].predict(SimpleNamespace(seq_ix=100+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
            timing[name].append((time.perf_counter()-start)/len(x)*1e6)
    head_loop(1,x[-1],net.kernel);start=time.perf_counter();head_loop(200000,x[-1],net.kernel);head_us=(time.perf_counter()-start)/200000*1e6
    report=dict(microseconds_per_row=timing,median_us={k:float(np.median(v)) for k,v in timing.items()},conditional_head_only_us=head_us,same_weight_and_state_arrays=True)
    (ROOT/'runs/v19_complementary/component_profile.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:process.cpu_affinity(allowed)
