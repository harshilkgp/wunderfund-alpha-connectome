"""Compare exact/approximate activations on a preselected uncontended CPU."""
from pathlib import Path
import os,sys,json,time,zipfile,importlib.util,hashlib
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
threadpool_limits(1)
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v36_target0_reuse';stage=ROOT/'submission36';exact=RUN/'exact_activation_runtime';exact.mkdir(exist_ok=True)
manifest=json.loads((RUN/'runtime_manifest.json').read_text())
for name in manifest['files']:(exact/name).write_bytes((stage/name).read_bytes())
with zipfile.ZipFile(ROOT/'submission26.zip') as z:
    for name in ('legacy_gru.py','temporal_net.py'):(exact/name).write_bytes(z.read(name))
with np.load(RUN/'isolation_inputs.npz') as z:x=z['x']
p=psutil.Process();allowed=p.cpu_affinity();ambient=psutil.cpu_percent(interval=1,percpu=True);chosen=0 if 0 in allowed else allowed[0];p.cpu_affinity([chosen])
choice=dict(cpu=chosen,ambient=ambient,reason='CPU0 fixed before fresh measurements after persistent30% background load was observed on originalCPU4; no model timings used for core choice')
(RUN/'runtime_cpu_choice.json').write_text(json.dumps(choice,indent=2))


def load(folder,alias):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net','fast_activations'):sys.modules.pop(name,None)
    sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location(alias,folder/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)


try:
    nets={};cold={};timing={}
    for name,folder in (('public9',ROOT/'submission9'),('public26',ROOT/'submission26'),('exact64',exact),('fast64',stage)):
        start=time.perf_counter();net=load(folder,'timing_'+name)
        for j,row in enumerate(x[:100]):net.predict(SimpleNamespace(seq_ix=990,step_in_seq=j,need_prediction=j>=99,state=row))
        cold[name]=time.perf_counter()-start;nets[name]=net;timing[name]=[]
        print(json.dumps(dict(phase='variant_cold_complete',name=name,seconds=cold[name])),flush=True)
    names=list(nets)
    for repeat in range(3):
        order=names[repeat:]+names[:repeat]
        if repeat%2:order=order[::-1]
        for name in order:
            start=time.perf_counter()
            for j,row in enumerate(x):nets[name].predict(SimpleNamespace(seq_ix=1000+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
            timing[name].append((time.perf_counter()-start)/len(x)*1e6)
    med={name:float(np.median(v)) for name,v in timing.items()};clean=json.loads((ROOT/'runs/v10_spectral/stream_probe.json').read_text())['median']['public_model9']
    estimates={}
    for name in ('public26','exact64','fast64'):
        raw=med[name]*39.4/60;paired=clean*med[name]/med['public9']*39.4/60;conservative=max(raw,paired)+cold[name]/60
        estimates[name]=dict(raw_minutes=raw,paired_minutes=paired,conservative_minutes=conservative,screen_passed=bool(conservative<58.5),ratio_to_public26=med[name]/med['public26'])
    report=dict(cpu_choice=choice,one_blas_thread=True,no_training_or_audit_concurrency=True,cold_seconds=cold,microseconds_per_row=timing,median_us=med,estimates=estimates,
        limitation='Windows timing; actual Linux scorer/I/O unmeasured. Exact and approximate variants differ only in activation implementation.')
    (RUN/'runtime_variants.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:p.cpu_affinity(allowed)
