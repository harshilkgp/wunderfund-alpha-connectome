"""Matched single-CPU timing against the exact publicly scored14 archive."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json,importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import psutil
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v20_distilled';process=psutil.Process();allowed=process.cpu_affinity();core=4 if 4 in allowed else allowed[0];process.cpu_affinity([core])
with np.load(RUN/'isolation_inputs.npz') as z:x=z['x']


def load(folder,alias):
    for name in ('parent15','backbone','legacy_gru','temporal_net','spectral_net','fast_readout','native_math'):sys.modules.pop(name,None)
    sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location(alias,folder/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)


def cpu_seconds():
    t=process.cpu_times();return t.user+t.system


try:
    folders=dict(selected20=RUN/'fortran_probe',original15=ROOT/'submission15',public14=RUN/'public14_runtime_control',public9=ROOT/'submission9');models={};cold={}
    for name,folder in folders.items():
        start=time.perf_counter();net=load(folder,'relative_'+name)
        for j,row in enumerate(x[:100]):net.predict(SimpleNamespace(seq_ix=1,step_in_seq=j,need_prediction=j>=99,state=row))
        cold[name]=time.perf_counter()-start;models[name]=net;print(json.dumps(dict(phase='relative_timing_initialized',name=name,cold_seconds=cold[name])),flush=True)
    wall={k:[] for k in models};cpu={k:[] for k in models}
    for repeat in range(3):
        names=list(models);names=names[repeat:]+names[:repeat]
        for name in names:
            c=cpu_seconds();start=time.perf_counter()
            for j,row in enumerate(x):models[name].predict(SimpleNamespace(seq_ix=100+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
            wall[name].append((time.perf_counter()-start)/len(x)*1e6);cpu[name].append((cpu_seconds()-c)/len(x)*1e6)
    wm={k:float(np.median(v)) for k,v in wall.items()};cm={k:float(np.median(v)) for k,v in cpu.items()}
    result=dict(one_logical_cpu=core,blas_threads=1,cold_seconds=cold,wall_us=wall,process_cpu_us=cpu,median_wall_us=wm,median_cpu_us=cm,
        ratio20_to_public14=wm['selected20']/wm['public14'],cpu_ratio20_to_public14=cm['selected20']/cm['public14'],ratio20_to_public9=wm['selected20']/wm['public9'],
        raw_callback_minutes={k:v*39.4/60 for k,v in wm.items()},public14_archive_sha256='5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414',
        limitation='Matched local comparison to user-reported valid public14; actual Linux evaluation time is not measured.')
    (RUN/'original_kernel_comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
finally:process.cpu_affinity(allowed)
