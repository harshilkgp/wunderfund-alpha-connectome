"""Same-process callback timing of submission4 and the exported submission6."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json,time
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from utils import DataPoint,FEATURE_COLUMNS

def load(folder,label):
    sys.path.insert(0,str(folder));sys.modules.pop('encoder',None)
    spec=importlib.util.spec_from_file_location(label,folder/'solution.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.pop(0)
    return module.PredictionModel()

def main():
    threadpool_limits(1)
    models={'submission4':load(ROOT/'runs/selection_v4/submission4_compiled','bench_v4'),
            'submission6':load(ROOT/'submission6','bench_v6')}
    data=[];pf=pq.ParquetFile(ROOT/'datasets/valid.parquet')
    for group in (0,1,100,101):
        tab=pf.read_row_group(group,columns=FEATURE_COLUMNS,use_threads=False)
        data.append((group,np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)))
    for model in models.values():model.predict(DataPoint(-1,0,False,np.zeros(112,np.float32)))
    timings={k:[] for k in models}
    for repeat in range(3):
        names=list(models) if repeat%2==0 else list(reversed(models))
        for name in names:
            model=models[name];start=time.perf_counter()
            for group,x in data:
                for step,row in enumerate(x):model.predict(DataPoint(group,step,step>=99,row))
            elapsed=time.perf_counter()-start;timings[name].append(elapsed/80000*1e6)
            print(json.dumps(dict(candidate=name,repeat=repeat,microseconds_per_row=timings[name][-1])),flush=True)
    result=dict(rows_per_repeat=80000,repeats=3,timings=timings,
                median_microseconds_per_row={k:float(np.median(v)) for k,v in timings.items()},
                projected_callback_minutes_39400000_rows={k:float(np.median(v))*39.4/60 for k,v in timings.items()},
                limitation='Windows laptop callback only, excludes data loading and first-call compilation. Competition server timing must be measured by submission.')
    (ROOT/'runs/adapt_v6/runtime_comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
