"""Check exact ONNX-to-PyTorch initialization and CPU training throughput."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import json
import time
import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn
from submission2.helpers.improve_model import ROOT, backbone

def reorder(a):
    return np.concatenate([a[128:256],a[:128],a[256:]],axis=0).copy()

def load_grus():
    weights={v.name:numpy_helper.to_array(v) for v in onnx.load(ROOT/'baseline/baseline.onnx').graph.initializer}
    layers=[]
    for i,ids in enumerate(((163,164,165),(183,184,185))):
        layer=nn.GRU(112 if i==0 else 128,128,batch_first=True)
        w,r,b=[weights[f'onnx::GRU_{j}'][0] for j in ids]
        with torch.no_grad():
            for key,value in [('weight_ih_l0',reorder(w)),('weight_hh_l0',reorder(r)),
                              ('bias_ih_l0',reorder(b[:384])),('bias_hh_l0',reorder(b[384:]))]:
                getattr(layer,key).copy_(torch.from_numpy(value))
        layers.append(layer)
    return layers,weights

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(31)
    layers,weights=load_grus()
    x=torch.randn(1,256,112)
    with torch.no_grad():
        h,_=layers[0](x)
        z,_=layers[1](h)
        p=z.numpy()@weights['onnx::MatMul_186']+weights['reg_head.bias']
    session=backbone()
    expected=session.run(['prediction'],{'features':x.numpy(),'hidden_0':np.zeros((1,1,128),np.float32),
                                          'hidden_1':np.zeros((1,1,128),np.float32)})[0]
    error=float(np.max(np.abs(p-expected)))
    assert error<1e-5,error
    print(json.dumps({'initialization_max_error':error}),flush=True)
    for batch,steps,threads in [(32,32,1),(64,32,1),(32,64,2),(64,32,2),(64,64,4)]:
        torch.set_num_threads(threads)
        layer=layers[1]
        opt=torch.optim.AdamW(layer.parameters(),lr=1e-5)
        xx=torch.randn(batch,steps,128)
        yy=torch.randn(batch,steps,128)
        times=[]
        for repeat in range(5):
            start=time.perf_counter()
            output,_=layer(xx)
            loss=(output-yy).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            times.append(time.perf_counter()-start)
        seconds=float(np.median(times[1:]))
        print(json.dumps({'batch':batch,'steps':steps,'threads':threads,'seconds':seconds,
                          'projected_full_pass_hours':seconds*211089907/(batch*steps)/3600}),flush=True)
