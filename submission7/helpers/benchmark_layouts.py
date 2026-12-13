from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np,psutil,time,json
from submission7.helpers.package_final import load
from utils import DataPoint
p=psutil.Process();p.cpu_affinity([12] if 12 in p.cpu_affinity() else [p.cpu_affinity()[0]])
module,f=load(ROOT/'submission7');_,c=load(ROOT/'submission7');_,old=load(ROOT/'submission6')
c.weights=tuple(np.ascontiguousarray(v) for v in c.weights)
models={'original6':old,'new7_F':f,'new7_C':c}
x=np.load(ROOT/'runs/v7_runtime/first_sequence.npy')[:5000]
for model in models.values():
    for i,row in enumerate(x[:100]):model.predict(DataPoint(-1,i,i>=99,row))
timings={k:[] for k in models}
for rep in range(3):
    names=list(models) if rep%2==0 else list(reversed(models))
    for name in names:
        start=time.perf_counter()
        for i,row in enumerate(x):models[name].predict(DataPoint(rep,i,i>=99,row))
        timings[name].append((time.perf_counter()-start)/len(x)*1e6)
report={'timings':timings,'medians':{k:float(np.median(v)) for k,v in timings.items()}}
(ROOT/'runs/v7_pack/layout_comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
