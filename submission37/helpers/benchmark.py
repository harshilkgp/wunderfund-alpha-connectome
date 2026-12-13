"""Paired timing against the confirmed closest architecture on one fixed CPU."""
from pathlib import Path
import sys,os,json,time,importlib.util,hashlib
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v37_lookup_runtime';threadpool_limits(1)
with np.load(ROOT/'runs/v36_target0_reuse/isolation_inputs.npz') as z:x=z['x']
process=psutil.Process();allowed=process.cpu_affinity();ambient=psutil.cpu_percent(interval=1,percpu=True);chosen=0 if 0 in allowed else allowed[0];process.cpu_affinity([chosen])


def load(folder,alias):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net','fast_activations'):sys.modules.pop(name,None)
    sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location(alias,folder/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)


try:
    nets={};cold={};timing={}
    for name,folder in (('public26',ROOT/'submission26'),('selected',ROOT/'submission37')):
        start=time.perf_counter();net=load(folder,'runtime_'+name)
        for j,row in enumerate(x[:100]):net.predict(SimpleNamespace(seq_ix=990,step_in_seq=j,need_prediction=j>=99,state=row))
        cold[name]=time.perf_counter()-start;nets[name]=net;timing[name]=[];print(json.dumps(dict(phase='cold_ready',name=name,seconds=cold[name])),flush=True)
    for repeat in range(3):
        for name in (('selected','public26') if repeat%2 else ('public26','selected')):
            start=time.perf_counter()
            for j,row in enumerate(x):nets[name].predict(SimpleNamespace(seq_ix=1000+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
            timing[name].append((time.perf_counter()-start)/len(x)*1e6)
    med={k:float(np.median(v)) for k,v in timing.items()};ratios=np.array(timing['selected'])/np.array(timing['public26']);ratio=max(med['selected']/med['public26'],float(np.quantile(ratios,.75)))
    parent=json.loads((ROOT/'runs/v26_dense_neural/runtime_serial.json').read_text());reference=max(parent['raw_callback_minutes'],parent['paired_control_callback_minutes'])
    normalized=reference*ratio+cold['selected']/60;raw=med['selected']*39.4/60+cold['selected']/60
    report=dict(one_logical_cpu=chosen,one_blas_thread=True,no_training_or_audit_concurrency=True,ambient_load=ambient,
        microseconds_per_row=timing,median_us=med,cold_seconds=cold,paired_ratios=ratios.tolist(),conservative_ratio_to_confirmed26=ratio,
        historical_conservative_parent_callback_minutes=reference,control_normalized_minutes=normalized,raw_current_host_minutes=raw,
        local_runtime_screen_passed=bool(ratio<=1. and normalized<58.5),
        screen_rule='No slower than confirmed26 using max(ratio of medians,paired75th percentile); calibrated conservative callbacks plus measured startup below58.5min',
        protocol_reason='Current host makes confirmed26 take117min in raw timing although it has scored successfully; use the closest scored architecture as matched control. Rule fixed before this measurement.',
        limitation='Control-normalized Windows estimate, not measured Linux scorer/I/O runtime; current raw host is degraded.')
    (RUN/'runtime_compare.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:process.cpu_affinity(allowed)
