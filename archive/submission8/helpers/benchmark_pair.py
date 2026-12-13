"""Budget a possible old-GRU/new-TCN ensemble on one logical CPU."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import importlib.util,time,json,numpy as np,psutil
from threadpoolctl import threadpool_limits
from utils import DataPoint


def load(source,*args):
    spec=importlib.util.spec_from_file_location('bench_'+source.parent.name,source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod.PredictionModel(*args)


threadpool_limits(1);process=psutil.Process();process.cpu_affinity([process.cpu_affinity()[0]])
x=np.load(ROOT/'runs/v7_runtime/first_sequence.npy')
old=ROOT/'runs/selection_v4/submission4_compiled/solution.py'
models=dict(tcn=load(ROOT/'submission8/helpers/runtime.py',ROOT/'runs/v8_tcn/pilot_raw/weights.npz'),
            old4_C=load(old),old4_F=load(old))
models['old4_F'].weights=tuple(np.asfortranarray(a) if a.ndim==2 and a.shape[0]>2 else a for a in models['old4_F'].weights)
for model in models.values():
    for j,row in enumerate(x[:100]):model.predict(DataPoint(-1,j,j>=99,row))
records={name:[] for name in models}
for repeat in range(3):
    for name in list(models)[::(-1 if repeat%2 else 1)]:
        model=models[name];start=time.perf_counter()
        for j,row in enumerate(x):model.predict(DataPoint(repeat,j,j>=99,row))
        us=(time.perf_counter()-start)/20000*1e6;records[name].append(us)
        print(json.dumps(dict(model=name,repeat=repeat,microseconds_per_row=us)),flush=True)
result=dict(timings=records,median_us={k:float(np.median(v)) for k,v in records.items()},
            projected_callback_minutes={k:float(np.median(v))*39.4/60 for k,v in records.items()},
            cpu=process.cpu_affinity(),limitation='Local Windows callback only; background training is active')
(ROOT/'runs/v8_tcn/paired_runtime.json').write_text(json.dumps(result,indent=2))
