"""Fresh Python-I proof of standalone module origins and callback agreement."""
from pathlib import Path
import sys,json
from types import SimpleNamespace
import numpy as np
stage=Path(sys.argv[1]).resolve();sys.path.insert(0,str(stage))
from solution import PredictionModel
with np.load(sys.argv[2]) as z:x=z['x'];expected=z['expected']
net=PredictionModel();actual=np.zeros_like(expected)
for j,row in enumerate(x):
    p=net.predict(SimpleNamespace(seq_ix=131313,step_in_seq=j,need_prediction=j>=99,state=row))
    if j<99:assert p is None
    else:
        assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-5,rtol=0)
origins={}
for name in ('solution','backbone','legacy_gru','temporal_net','orderflow'):
    path=Path(sys.modules[name].__file__).resolve();assert path.is_relative_to(stage),(name,path);origins[name]=str(path)
report=dict(rows=len(x),fresh_python_isolated_mode=True,module_origins=origins,max_error=float(abs(actual[99:]-expected[99:]).max()),bit_exact=bool(np.array_equal(actual,expected)))
Path(sys.argv[3]).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
