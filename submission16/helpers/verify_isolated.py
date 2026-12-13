"""Exercise only the extracted ZIP in a fresh Python isolated-mode process."""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
stage=Path(sys.argv[1]).resolve();sys.path.insert(0,str(stage))
from solution import PredictionModel
with np.load(sys.argv[2]) as z:x=z['x'];expected=z['expected']
net=PredictionModel();actual=np.zeros_like(expected)
for j,row in enumerate(x):
    p=net.predict(SimpleNamespace(seq_ix=162152,step_in_seq=j,need_prediction=j>=99,state=row))
    if j<99:assert p is None
    else:assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
np.testing.assert_array_equal(actual,expected)
origins={}
for name in ('solution','parent15','backbone','legacy_gru','temporal_net','spectral_net','fast_readout'):
    p=Path(sys.modules[name].__file__).resolve();assert p.is_relative_to(stage),(name,p);origins[name]=str(p)
for name in ('native_math','fast_activations','student_linear'):
    if name in sys.modules:
        p=Path(sys.modules[name].__file__).resolve();assert p.is_relative_to(stage);origins[name]=str(p)
report=dict(rows=len(x),fresh_python_isolated_mode=True,module_origins=origins,max_error=float(abs(actual-expected).max()),bit_exact=True)
Path(sys.argv[3]).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
