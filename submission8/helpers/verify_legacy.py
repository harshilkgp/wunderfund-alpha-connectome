"""Check the optimized legacy component before considering an ensemble."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import json,time,importlib.util,numpy as np,psutil
from threadpoolctl import threadpool_limits
from utils import DataPoint
from submission8.helpers.legacy_runtime import PredictionModel
RUN=ROOT/'runs/v8_tcn'
with np.load(ROOT/'runs/selection_v4/submission4_compiled/weights.npz') as z:weights={k:z[k] for k in z.files}
weights['powers']=np.ones(2,np.float32);weights['scales']=np.ones(2,np.float32)
np.savez(RUN/'legacy_weights.npz',**weights)
path=ROOT/'runs/selection_v4/submission4_compiled/solution.py'
spec=importlib.util.spec_from_file_location('legacy_reference',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
reference=mod.PredictionModel();reference.weights=reference.weights[:-2]+(weights['powers'],weights['scales'])
candidate=PredictionModel(RUN/'legacy_weights.npz')
x=np.load(ROOT/'runs/v7_runtime/first_sequence.npy')
threadpool_limits(1);process=psutil.Process();process.cpu_affinity([process.cpu_affinity()[0]])
for m in (reference,candidate):
    for j,row in enumerate(x[:100]):m.predict(DataPoint(-1,j,j>=99,row))
actual=np.zeros((20000,2),np.float32);expected=actual.copy()
for j,row in enumerate(x):
    point=DataPoint(1,j,j>=99,row);a=reference.predict(point);b=candidate.predict(point)
    if j>=99:expected[j]=a;actual[j]=b
np.testing.assert_allclose(actual[99:],expected[99:],atol=1e-5,rtol=1e-5)
times=[]
for rep in range(3):
    start=time.perf_counter()
    for j,row in enumerate(x):candidate.predict(DataPoint(2+rep,j,j>=99,row))
    times.append((time.perf_counter()-start)/20000*1e6)
result=dict(rows=20000,max_error=float(abs(actual-expected).max()),timings_us=times,
            median_us=float(np.median(times)),cpu=process.cpu_affinity())
(RUN/'legacy_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
