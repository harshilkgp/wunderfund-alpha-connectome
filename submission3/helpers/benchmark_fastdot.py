"""Compare BLAS and compiled SIMD matrix-vector reductions on real inputs."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import importlib.util
import time
import numpy as np
import pyarrow.parquet as pq
import psutil
from utils import FEATURE_COLUMNS,DataPoint

psutil.Process().cpu_affinity([0])
table=pq.ParquetFile(ROOT/'datasets/valid.parquet').read_row_group(0,columns=FEATURE_COLUMNS)
x=np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
outputs={}
for name in ('submission4_compiled','fastdot_pilot'):
    spec=importlib.util.spec_from_file_location(name,ROOT/'runs/selection_v4'/name/'solution.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.PredictionModel()
    start=time.perf_counter()
    model.predict(DataPoint(-1,0,False,x[0]))
    print(name,'compile seconds',time.perf_counter()-start,flush=True)
    for seq in range(2):
        actual=np.zeros((20000,2),np.float32)
        start=time.perf_counter()
        for step,row in enumerate(x):
            p=model.predict(DataPoint(seq,step,step>=99,row))
            if step>=99: actual[step]=p
        print(name,seq,'us/row',(time.perf_counter()-start)*50,flush=True)
    outputs[name]=actual
a,b=outputs.values()
print('max error',float(np.max(np.abs(a-b))),flush=True)
np.testing.assert_allclose(a[99:],b[99:],atol=1e-4,rtol=1e-4)
