"""Paired, one-thread callback runtime on a full 20,000-row sequence."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import json,time
import numpy as np
from threadpoolctl import threadpool_limits
from submission7.helpers.package_final import load
from utils import DataPoint


def main():
    threadpool_limits(1)
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity()
    core=12 if 12 in allowed else allowed[0]
    process.cpu_affinity([core])
    x=np.load(ROOT/'runs/v7_runtime/first_sequence.npy')
    assert x.shape==(20000,112)
    models={name:load(ROOT/name)[1] for name in ('submission6','submission7')}
    for model in models.values():
        for step,row in enumerate(x[:100]):model.predict(DataPoint(-1,step,step>=99,row))
    timings={name:[] for name in models}
    for repeat in range(3):
        order=list(models) if repeat%2==0 else list(reversed(models))
        for name in order:
            start=time.perf_counter()
            for step,row in enumerate(x):models[name].predict(DataPoint(repeat,step,step>=99,row))
            us=(time.perf_counter()-start)/len(x)*1e6;timings[name].append(us)
            print(json.dumps(dict(model=name,repeat=repeat,microseconds_per_row=us)),flush=True)
    medians={k:float(np.median(v)) for k,v in timings.items()}
    result=dict(rows_per_repeat=len(x),repeats=3,logical_cpu_affinity=core,timings=timings,median_microseconds_per_row=medians,
        projected_callback_minutes_39400000_rows={k:v*39.4/60 for k,v in medians.items()},
        reduction_vs_submission6=1-medians['submission7']/medians['submission6'],
        limitation='Local Windows CPU, BLAS limited to one thread. Excludes dataset loading, scorer overhead and first-call compilation. Linux server runtime remains unknown.')
    (ROOT/'runs/v7_pack').mkdir(parents=True,exist_ok=True)
    (ROOT/'runs/v7_pack/runtime.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
