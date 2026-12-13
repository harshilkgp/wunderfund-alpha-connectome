"""Training-only RMS diagnostic for the newly added temporal features."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission3.helpers.refine_features import ROOT,RUN,extra_features
from utils import FEATURE_COLUMNS

threadpool_limits(1)
t=dict(np.load(RUN/'transforms.npz'))
pf=pq.ParquetFile(ROOT/'datasets/train.parquet')
groups=np.random.default_rng(1801).permutation(pf.num_row_groups)[:128]
squares=np.zeros(48)
total=0.
for group in groups:
    table=pf.read_row_group(int(group),columns=FEATURE_COLUMNS+['t0','t1'],use_threads=False)
    x=np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    y=np.column_stack([table[c].to_numpy() for c in ('t0','t1')])[99:]
    w=np.abs(np.clip(y,-2,2)).mean(axis=1)
    f=extra_features(x,t['projection'])[99:]
    squares+=np.sum(w[:,None]*f*f,axis=0,dtype=np.float64)
    total+=float(w.sum(dtype=np.float64))
rms=np.sqrt(squares/total).astype(np.float32)
np.save(RUN/'extra_feature_training_rms.npy',rms)
report={'training_sequences':128,'feature_rms':rms.tolist(),
        'median_rms_by_span':{str(span):float(np.median(rms[16*i:16*i+16])) for i,span in enumerate((8,128,2048))}}
(RUN/'extra_feature_scale_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
