"""Check fused deployment against independent original network callbacks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission10.helpers.common import *
from submission10.helpers.bundle import load,export_stage,benchmark
from submission10.helpers.runtime import PredictionModel as SpectralStream
from threadpoolctl import threadpool_limits
from utils import DataPoint


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);threadpool_limits(limits=1);torch.manual_seed(100313)
    model=SpectralNet();model.eval()
    with torch.no_grad():model.head.weight.normal_(std=.05);model.skip.weight.normal_(std=.001)
    control=dict(source='submission9',path=str(PUBLIC));config=dict(family='control_spectral',fused=True,coef=[[.7,.1,.3,-.1],[.1,.8,-.1,.2]],bias=[.01,-.02],scales=[.75,.5],powers=[.85,1.15])
    stage=RUN/'fused_probe';export_stage(model,config,control,stage)
    fused=load(stage);base=load(PUBLIC);spectral=SpectralStream(stage/'spectral_weights.npz');reader=Reader('valid')
    errors=[];sample=None;torch.set_flush_denormal(False)
    for g in (0,101):
        x,_,_=reader.read(g);sample=x;maximum=0.
        for j,row in enumerate(x):
            point=DataPoint(g,j,j>=99,row);a=fused.predict(point);b=base.predict(point);s=spectral.predict(point)
            if j<99:assert a is None and b is None and s is None
            else:
                raw=np.r_[b,s]@np.asarray(config['coef'],np.float32).T+np.asarray(config['bias'],np.float32)
                expected=calibrate(raw,config);maximum=max(maximum,float(abs(a-expected).max()))
        assert maximum<2e-6,maximum;errors.append(dict(group=g,max_error=maximum));print(json.dumps(errors[-1]),flush=True)
    generic=RUN/'generic_probe';export_stage(model,dict(config,fused=False),control,generic)
    timing=benchmark(dict(fused=stage,generic=generic),sample)
    report=dict(independent_callback_rows_checked=40000,sequences=errors,runtime=timing)
    (RUN/'fused_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
