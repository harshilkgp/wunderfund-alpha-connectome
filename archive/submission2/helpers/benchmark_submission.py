"""Paired, single-core callback timing; platform hardware can differ."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import psutil
import pyarrow.parquet as pq
from baseline.solution import PredictionModel as Baseline
from utils import DataPoint, FEATURE_COLUMNS

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--core',type=int,default=0)
args=parser.parse_args()
psutil.Process().cpu_affinity([args.core])
stage=root/'runs/temporal_readout/submission'
spec=importlib.util.spec_from_file_location('submitted_solution',stage/'solution.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
models={'baseline':Baseline(),'candidate':module.PredictionModel()}
table=pq.ParquetFile(root/'datasets/valid.parquet').read_row_group(0,columns=FEATURE_COLUMNS)
x=np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
results={name:[] for name in models}
for repeat in range(4):
    order=list(models) if repeat%2==0 else list(reversed(models))
    for name in order:
        model=models[name]
        # Exclude initialization and data loading; use real feature vectors.
        cpu=time.process_time()
        wall=time.perf_counter()
        for step in range(8000):
            value=model.predict(DataPoint(repeat,step,step>=99,x[step]))
            if step>=99 and (value.shape!=(2,) or not np.isfinite(value).all()):
                raise ValueError('Invalid callback result')
        results[name].append({'wall_us_per_row':(time.perf_counter()-wall)*1e6/8000,
                              'cpu_us_per_row':(time.process_time()-cpu)*1e6/8000})
report={'cpu_core':args.core,'rows_per_repeat':8000,'repeats':4,'timings':results,
        'note':'Local Windows timing, excluding data loading; Linux platform time is unknown.'}
for name,times in results.items():
    report[name]={k:float(np.median([v[k] for v in times])) for k in times[0]}
report['relative_wall_time']=report['candidate']['wall_us_per_row']/report['baseline']['wall_us_per_row']
report['candidate_projected_wall_minutes']=report['candidate']['wall_us_per_row']*39.4/60
report['candidate_projected_cpu_minutes']=report['candidate']['cpu_us_per_row']*39.4/60
(stage/f'timing_core_{args.core}.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
