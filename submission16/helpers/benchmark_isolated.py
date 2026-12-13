"""Measure cold start and serial single-CPU callbacks, without training imports."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json,importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import psutil
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
stage=Path(sys.argv[1]).resolve();root=Path(sys.argv[2]).resolve();inputs=Path(sys.argv[3]);destination=Path(sys.argv[4])
with np.load(inputs) as z:x=z['x']
process=psutil.Process();allowed=process.cpu_affinity()
# Use the same fixed single logicalCPU as the matched public-control comparison.
# Ambient load is diagnostic; no core is selected using candidate timings.
ambient=psutil.cpu_percent(interval=1,percpu=True)
chosen=4 if 4 in allowed else allowed[0];process.cpu_affinity([chosen])


def load(folder,alias):
    for name in ('parent15','backbone','legacy_gru','temporal_net','spectral_net','fast_readout'):sys.modules.pop(name,None)
    sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location(alias,folder/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)


try:
    cold={};nets={}
    for name,folder in (('selected',stage),('public_model9',root/'submission9')):
        start=time.perf_counter();net=load(folder,'timing_'+name)
        for j,row in enumerate(x[:100]):net.predict(SimpleNamespace(seq_ix=990,step_in_seq=j,need_prediction=j>=99,state=row))
        cold[name]=time.perf_counter()-start;nets[name]=net
    timing={k:[] for k in nets}
    for repeat in range(3):
        for name in list(nets)[::(-1 if repeat%2 else 1)]:
            start=time.perf_counter()
            for j,row in enumerate(x):nets[name].predict(SimpleNamespace(seq_ix=1000+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
            timing[name].append((time.perf_counter()-start)/len(x)*1e6)
    med={k:float(np.median(v)) for k,v in timing.items()};ratio=med['selected']/med['public_model9']
    clean=json.loads((root/'runs/v10_spectral/stream_probe.json').read_text())['median']['public_model9']
    raw=med['selected']*39.4/60;paired=clean*ratio*39.4/60;conservative=max(raw,paired)+cold['selected']/60
    report=dict(one_logical_cpu=chosen,one_blas_thread=True,serial_no_training_or_audit_concurrency=True,ambient_load_before_timing=ambient,core_chosen_before_model_timing=True,
                microseconds_per_row=timing,median_us=med,ratio_to_public9=ratio,cold_seconds=cold,
                raw_callback_minutes=raw,paired_control_callback_minutes=paired,conservative_callback_plus_startup_minutes=conservative,
                local_runtime_screen_passed=bool(conservative<58.5),screen_rule='Conservative max(raw,paired) plus measured startup below58.5minutes, leaving1.5minutes under60 forI/O; startup is counted once',
                limitation='Windows callback/startup timing; paired scaling to a historical clean baseline. Actual Linux platform and scorer I/O unmeasured.')
    destination.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:process.cpu_affinity(allowed)
