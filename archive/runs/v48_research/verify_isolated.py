"""Fresh isolated interpreter: no repository imports, training libraries or data."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,time
import numpy as np

stage=Path(sys.argv[1]).resolve();sys.path.insert(0,str(stage))
from solution import PredictionModel
with np.load(sys.argv[2],allow_pickle=False) as z:x=z['x'];expected=z['expected']
start=time.perf_counter();net=PredictionModel();actual=np.zeros_like(expected)
for j,row in enumerate(x):
    p=net.predict(SimpleNamespace(seq_ix=480999,step_in_seq=j,need_prediction=j>=99,state=row))
    if j<99:assert p is None
    else:
        assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all()
        actual[j]=p
np.testing.assert_array_equal(actual,expected)
origins={}
for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net','fast_activations'):
    path=Path(sys.modules[name].__file__).resolve()
    assert path.is_relative_to(stage),(name,path)
    origins[name]=str(path)
for name in ('torch','onnxruntime','lightgbm'):
    assert name not in sys.modules,name
report=dict(rows=len(x),fresh_python_isolated_mode=True,module_origins=origins,bit_exact=True,
    max_error=float(abs(actual-expected).max()),wall_seconds=time.perf_counter()-start)
try:
    import psutil
    memory=psutil.Process().memory_info()
    report['peak_working_set_bytes']=getattr(memory,'peak_wset',memory.rss)
    assert report['peak_working_set_bytes']<16_000_000_000
except ImportError:pass
Path(sys.argv[3]).write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
