"""Compare isolated Python-call overhead; never train from validation labels."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
from baseline.solution import PredictionModel as Baseline
from utils import DataPoint

root=Path(__file__).resolve().parents[2]
path=root/'runs/temporal_readout/pilot_submission/solution.py'
spec=importlib.util.spec_from_file_location('fused',path)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
size=10000
x=np.random.default_rng(7).normal(size=(size,112)).astype(np.float32)
for name,model in [('baseline',Baseline()),('fused',mod.PredictionModel())]:
    start=time.perf_counter()
    for i in range(size):
        model.predict(DataPoint(0,i,i>=99,x[i]))
    print(name,(time.perf_counter()-start)*1e6/size,flush=True)

opts=ort.SessionOptions()
opts.intra_op_num_threads=opts.inter_op_num_threads=1
opts.add_session_config_entry('session.intra_op.allow_spinning','0')
session=ort.InferenceSession(str(path.parent/'model.onnx'),opts,providers=['CPUExecutionProvider'])
features=np.zeros((1,1,112),np.float32)
out=np.empty((1,1,2),np.float32)
states=[[np.zeros((1,1,n),np.float32) for n in (128,128,112,112)] for j in range(2)]
bindings=[]
for j in range(2):
    bind=session.io_binding()
    bind.bind_cpu_input('features',features)
    for name,value in zip(['hidden_0','hidden_1','ema_fast','ema_slow'],states[j]):
        bind.bind_cpu_input(name,value)
    for name,value in zip(['prediction','next_hidden_0','next_hidden_1','next_ema_fast','next_ema_slow'],[out]+states[1-j]):
        bind.bind_output(name,'cpu',0,np.float32,value.shape,value.ctypes.data)
    bindings.append(bind)
start=time.perf_counter()
for i in range(size):
    features[0,0]=x[i]
    session.run_with_iobinding(bindings[i%2])
print('bound',(time.perf_counter()-start)*1e6/size,flush=True)
