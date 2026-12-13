"""Compare TCN matrix layouts using complete, paired streaming sequences."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import time,json,numpy as np,psutil
from threadpoolctl import threadpool_limits
from submission8.helpers.runtime import PredictionModel
from utils import DataPoint
RUN=ROOT/'runs/v8_tcn';path=ROOT/'submission8/network_weights.npz'
models=dict(C=PredictionModel(path),F=PredictionModel(path))
w=list(models['C'].weights);w[2]=np.ascontiguousarray(w[2]);w[4]=np.ascontiguousarray(np.stack(w[4]));models['C'].weights=tuple(w)
w=list(models['F'].weights);w[2]=np.asfortranarray(w[2]);w[4]=tuple(np.asfortranarray(a) for a in w[4]);models['F'].weights=tuple(w)
threadpool_limits(1);process=psutil.Process();process.cpu_affinity([process.cpu_affinity()[0]])
x=np.load(ROOT/'runs/v7_runtime/first_sequence.npy');records={k:[] for k in models};saved={}
for model in models.values():
    for j,row in enumerate(x[:100]):model.predict(DataPoint(-1,j,j>=99,row))
for rep in range(3):
    for name in list(models)[::(-1 if rep%2 else 1)]:
        model=models[name];start=time.perf_counter();pred=np.zeros((20000,2),np.float32)
        for j,row in enumerate(x):
            p=model.predict(DataPoint(rep,j,j>=99,row))
            if j>=99:pred[j]=p
        us=(time.perf_counter()-start)/20000*1e6;records[name].append(us);saved[name]=pred
        print(json.dumps(dict(layout=name,rep=rep,microseconds_per_row=us)),flush=True)
np.testing.assert_allclose(saved['C'],saved['F'],atol=2e-5,rtol=2e-5)
(RUN/'layout_benchmark.json').write_text(json.dumps(dict(timings=records,median_us={k:float(np.median(v)) for k,v in records.items()},
    max_output_difference=float(abs(saved['C']-saved['F']).max()),cpu=process.cpu_affinity()),indent=2))
