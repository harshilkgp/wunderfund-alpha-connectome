"""Exercise both nonzero candidate families before fitting selects a winner."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import *
from submission21.helpers.bundle import export,load
from submission21.helpers.evaluate import public14_head,apply14,apply,C14
from submission12.helpers.core import Extractor
from threadpoolctl import threadpool_limits
from utils import DataPoint
import psutil

threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
process=psutil.Process();allowed=process.cpu_affinity()
if 0 in allowed:process.cpu_affinity([0])
with np.load(ROOT/'runs/v14_fast_head/normalizer.npz') as z:norm={k:z[k].copy() for k in ('mean','std')}
x,y,mask=Reader('valid').read(2);x=x[:1500];rows=np.arange(len(x));f=Encoder().extract(x,rows)
_,base9=Extractor().extract(x,rows);old=public14_head()
with torch.no_grad():base=apply14(old(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
reports=[]
for i,family in enumerate(('quadratic','distribution')):
    torch.manual_seed(210290+i);model=make_net(family,norm);model.eval()
    with torch.no_grad():
        model.readout.weight.normal_(std=.03);model.readout.bias.normal_(std=.02)
        if family=='quadratic':model.skip.weight.normal_(std=.002)
    config=dict(family=family,blends=[.2,.35]);stage=RUN/'probe'/family
    export(model,config,stage);native=load(stage)
    with torch.no_grad():expected=apply(model(torch.from_numpy(f)).numpy(),base,config)
    actual=np.zeros_like(expected);feature_error=0.;torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        p=native.predict(DataPoint(210292,j,j>=99,row))
        feature_error=max(feature_error,float(abs(native.parent.hstate[0]-f[j]).max()))
        if j<99:assert p is None
        else:actual[j]=p
    error=float(abs(actual[99:]-expected[99:]).max())
    assert error<3e-4,error
    assert feature_error<3e-4,feature_error
    d=dict(family=family,rows=len(x),nonzero_readout=True,max_prediction_error=error,max_feature_error=feature_error)
    reports.append(d);print(json.dumps(d),flush=True)
(RUN/'native_probe.json').write_text(json.dumps(dict(families=reports,passed=True),indent=2))
