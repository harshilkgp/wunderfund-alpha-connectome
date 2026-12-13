"""Nonzero residual parity against independent GRU/CNN/FFT reference features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from submission22.helpers.bundle import export,load
from submission14.helpers.core import Encoder
from threadpoolctl import threadpool_limits
from utils import DataPoint
import psutil

threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
p=psutil.Process();allowed=p.cpu_affinity()
if 0 in allowed:p.cpu_affinity([0])
with np.load(DATA/'normalizer.npz') as z:
    norm=dict(mean=np.r_[z['mean'],np.zeros(258)].astype(np.float32),
              std=np.r_[z['std'],np.full(256,.2),np.full(2,.5)].astype(np.float32))
torch.manual_seed(220290);model=Head(norm,rank=0);model.eval()
x,y,_=Reader('valid').read(2);x=x[:1500];rows=np.arange(len(x))
f=Encoder().extract(x,rows);latent,base9=Extractor().extract(x,rows);old=old_head()
with torch.no_grad():
    base=apply14(old(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
    assert not model(torch.from_numpy(pack(f,latent,base))).any()
    model.readout.weight.normal_(std=.03);model.readout.bias.normal_(std=.02);model.skip.weight.normal_(std=.001)
    expected=base+np.asarray([.25,.5],np.float32)*model(torch.from_numpy(pack(f,latent,base))).numpy()
config=dict(family='linear',blends=[.25,.5],residual_mode=True);stage=RUN/'native_linear_probe'
export(model,config,stage);native=load(stage);actual=np.zeros_like(expected);torch.set_flush_denormal(False)
for j,row in enumerate(x):
    out=native.predict(DataPoint(220292,j,j>=99,row))
    if j<99:assert out is None
    else:actual[j]=out
error=float(abs(actual[99:]-expected[99:]).max());assert error<3e-4,error
d=dict(rows=len(x),nonzero_residual=True,exact_zero_residual_before_parameter_change=True,max_prediction_error=error,passed=True)
(RUN/'native_linear_probe.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
