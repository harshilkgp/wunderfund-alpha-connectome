"""Export diagonal oscillators; prove full FFT and one-row recurrence agree."""
from pathlib import Path
import os,sys,json,time,importlib.util
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet
from submission10.helpers.data import RUN,Reader,normalizer,features
from submission10.helpers.runtime import PredictionModel
from utils import DataPoint


def arrays(model,norm):
    def n(value):return value.detach().cpu().numpy().copy()
    result=dict(mean=norm['mean'],std=norm['std'],embed=n(model.embed.weight),bembed=n(model.embed.bias),
       lnw=np.stack([n(b.norm.weight) for b in model.blocks]+[n(model.norm.weight)]),
       lnb=np.stack([n(b.norm.bias) for b in model.blocks]+[n(model.norm.bias)]),
       project=np.stack([n(b.project.weight) for b in model.blocks]),
       bproject=np.stack([n(b.project.bias) for b in model.blocks]),
       mix=np.stack([n(b.mix.weight) for b in model.blocks]),bmix=np.stack([n(b.mix.bias) for b in model.blocks]),
       direct=np.stack([n(b.memory.direct) for b in model.blocks]),
       head=n(model.head.weight),bhead=n(model.head.bias),skip=n(model.skip.weight),bskip=n(model.skip.bias),
       scales=np.ones(2,np.float32),powers=np.ones(2,np.float32),stride=np.array([model.stride],np.int64))
    values=[]
    for block in model.blocks:
        log_a,_,bb,cc=block.memory.discrete()
        # Double recurrence avoids accumulating the rounded complex64 pole
        # error over20k rows; coefficients/inputs still match trained float32.
        aa=np.exp(n(log_a).astype(np.complex128))
        values.append((aa.real,aa.imag,n(bb).astype(np.float64),n(cc).real.astype(np.float64),n(cc).imag.astype(np.float64)))
    for i,name in enumerate(('ar','ai','b','cr','ci')):result[name]=np.stack([v[i] for v in values])
    return result


def main():
    import psutil
    torch.set_num_threads(4);torch.set_num_interop_threads(1);threadpool_limits(limits=1)
    torch.manual_seed(100103);model=SpectralNet();model.eval()
    with torch.no_grad():model.head.weight.normal_(std=.05);model.skip.weight.normal_(std=.001)
    norm=normalizer();RUN.mkdir(exist_ok=True,parents=True)
    path=RUN/'probe_stream_weights.npz';np.savez(path,**arrays(model,norm))
    stream=PredictionModel(path);reader=Reader('valid');x,y,mask=reader.read(0)
    torch.set_flush_denormal(True)
    f=features(x,norm)
    with torch.no_grad():expected=model(torch.from_numpy(f[None]),return_states=False)[0].numpy()[0]
    torch.set_flush_denormal(False);actual=np.zeros_like(expected);feature_error=0
    for j,row in enumerate(x):
        pp=stream.predict(DataPoint(0,j,j>=99,row))
        if j>=99:actual[j]=pp
        if j in (0,99,1000,10000,19999):feature_error=max(feature_error,float(abs(stream.f-f[j]).max()))
    error=float(abs(actual[99:]-expected[99:]).max())
    print(json.dumps(dict(streaming_prediction_error=error,input_feature_error=feature_error)),flush=True)
    assert feature_error<2e-4 and error<2e-4,(feature_error,error)
    # Pair against the actual public-scored model9 runtime. No training process
    # runs during this timing, all libraries and CPU affinity are controlled.
    sys.path.insert(0,str(ROOT/'submission9'))
    try:
        spec=importlib.util.spec_from_file_location('public_model9',ROOT/'submission9/solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);reference=module.PredictionModel()
    finally:sys.path.pop(0)
    models=dict(spectral=stream,public_model9=reference)
    for m in models.values():
        for j,row in enumerate(x[:100]):m.predict(DataPoint(-1,j,j>=99,row))
    process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
    try:
        timing={k:[] for k in models}
        for repeat in range(3):
            for name in list(models)[::(-1 if repeat%2 else 1)]:
                torch.set_flush_denormal(False);start=time.perf_counter()
                for j,row in enumerate(x):models[name].predict(DataPoint(100+repeat,j,j>=99,row))
                timing[name].append((time.perf_counter()-start)/20000*1e6)
        report=dict(streaming_prediction_error=error,input_feature_error=feature_error,
                    microseconds_per_row=timing,median={k:float(np.median(v)) for k,v in timing.items()},
                    one_cpu=allowed[0],flush_denormal_disabled=True)
        report['stride']=model.stride
        (RUN/f'stream_probe_stride{model.stride}.json').write_text(json.dumps(report,indent=2))
        if not (RUN/'stream_probe.json').exists():(RUN/'stream_probe.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
    finally:process.cpu_affinity(allowed)


if __name__=='__main__':main()
