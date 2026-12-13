"""Pair the fused callback against the already verified model8 callback."""
from pathlib import Path
import sys,os,shutil,time,json,importlib.util
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import psutil
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from utils import DataPoint,FEATURE_COLUMNS
RUN=ROOT/'runs/v9_recurrent'


def load(stage,label):
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location(label,stage/'solution.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        return mod.PredictionModel()
    finally:sys.path.pop(0)


def main():
    folder=RUN/'fused_smoke';folder.mkdir(parents=True,exist_ok=True)
    for name in ('legacy_gru.py','temporal_net.py','network_weights.npz','legacy_weights.npz','stack.npz'):
        shutil.copy2(ROOT/f'submission8/{name}',folder/name)
    shutil.copy2(ROOT/'submission9/helpers/fused_runtime.py',folder/'solution.py')
    threadpool_limits(limits=1)
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet',memory_map=True)
    tab=pf.read_row_group(2,columns=FEATURE_COLUMNS,use_threads=False)
    x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    del tab,pf
    models=dict(fused=load(folder,'fused'),separate=load(ROOT/'submission8','unfused'))
    for model in models.values():
        for i,row in enumerate(x[:100]):model.predict(DataPoint(-1,i,i>=99,row))
    process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
    try:
        values={};timings={name:[] for name in models}
        for repeat in range(3):
            for name in list(models)[::(-1 if repeat%2 else 1)]:
                output=[];start=time.perf_counter()
                for i,row in enumerate(x):
                    p=models[name].predict(DataPoint(90000+repeat,i,i>=99,row))
                    if i>=99:output.append(p)
                timings[name].append((time.perf_counter()-start)/20000*1e6)
                if repeat==0:values[name]=np.asarray(output)
        np.testing.assert_array_equal(values['fused'],values['separate'])
        result=dict(microseconds_per_row=timings,median={k:float(np.median(v)) for k,v in timings.items()},
                    exact_predictions_compared=19901,one_logical_cpu=allowed[0],one_blas_thread=True)
        (RUN/'fused_runtime_report.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    finally:process.cpu_affinity(allowed)


if __name__=='__main__':main()
