from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import time,json,numpy as np
from submission7.helpers.package_final import load
from utils import DataPoint
module,model=load(ROOT/'submission7')
x=np.load(ROOT/'runs/v7_runtime/first_sequence.npy')
tot=np.zeros(5)
for step,row in enumerate(x[:5000]):
    start=time.perf_counter();module.Encoder.predict(model,DataPoint(0,step,step>=99,row));a=time.perf_counter()
    module.update_tree_features(row,step,model.tree_ema,model.tree_history,model.tree_first,model.tree_features);b=time.perf_counter()
    module.finish(model.f,model.buffers[7],model.buffers[8],model.tree_features,model.coef4,model.head4,model.bias4,model.bases,model.blends,*model.packed);c=time.perf_counter()
    module.packed_values(model.tree_features,*model.packed);d=time.perf_counter()
    raw=model.coef4@model.f[:625]+model.head4@model.buffers[7]+model.bias4;e=time.perf_counter()
    if step>=100:tot+=np.array([a-start,b-a,c-b,d-c,e-d])
print(json.dumps(dict(base_us=tot[0]/4900*1e6,features_us=tot[1]/4900*1e6,finish_us=tot[2]/4900*1e6,forest_us=tot[3]/4900*1e6,linear_us=tot[4]/4900*1e6)),flush=True)
