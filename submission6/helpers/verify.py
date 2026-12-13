"""Verify compiled tree export and causal streaming against batch inference."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import argparse,importlib.util,json,time
import numpy as np
import lightgbm as lgb
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission6.helpers.features import RUN,extract
from submission6.helpers.export import export
from utils import DataPoint,FEATURE_COLUMNS,weighted_pearson

def load(stage):
    sys.path.insert(0,str(stage))
    sys.modules.pop('encoder',None)
    spec=importlib.util.spec_from_file_location('tree_submission',stage/'solution.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.pop(0)
    return module,module.PredictionModel()

def verify(name):
    threadpool_limits(1)
    stage=export(name)
    module,model=load(stage)
    boosters=[lgb.Booster(model_file=str(RUN/name/f't{k}.txt')) for k in range(2)]
    configs=[json.loads((RUN/name/f't{k}_selection.json').read_text())['config'] for k in range(2)]
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet')
    # Compile before timing, while retaining the measured initialization cost.
    started=time.perf_counter()
    model.predict(DataPoint(-1,0,False,np.zeros(112,np.float32)))
    compilation=time.perf_counter()-started
    stats=[]; saved=None
    for group in (0,1,100,101):
        data=extract(group,'valid')
        table=pf.read_row_group(group,columns=FEATURE_COLUMNS,use_threads=False)
        x=np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        expected=np.empty((20000,2),np.float32)
        for k in range(2):
            c=configs[k];z=data['raw'][:,k]+c['blend']*boosters[k].predict(data['x'],num_threads=1)
            expected[:,k]=c['scale']*np.sign(z)*np.abs(z)**c['power']
        # First check tree flattening on exact training feature vectors.
        for row in (99,1000,5000,19999):
            value=module.tree_values(data['x'][row],*model.trees)
            reference=np.array([b.predict(data['x'][row:row+1],num_threads=1)[0] for b in boosters])
            np.testing.assert_allclose(value,reference,atol=1e-9,rtol=1e-9)
        actual=np.zeros_like(expected);max_feature_error=0.
        start=time.perf_counter()
        for step,row in enumerate(x):
            value=model.predict(DataPoint(group,step,step>=99,row))
            if step<99: assert value is None
            else:
                assert value.shape==(2,) and value.dtype==np.float32 and np.isfinite(value).all()
                actual[step]=value
            if step in (99,1000,5000,19999):
                max_feature_error=max(max_feature_error,float(np.max(np.abs(model.g-data['x'][step]))))
                np.testing.assert_allclose(model.g,data['x'][step],atol=1e-4,rtol=1e-4)
        seconds=time.perf_counter()-start
        errors=np.max(np.abs(actual[99:]-expected[99:]),axis=1)
        # Float32 GRU/EMA differences may cross a tree threshold very rarely.
        # Report those explicitly and bound both frequency and scored-metric drift.
        assert np.mean(errors>1e-4)<.002
        mask=data['scored']
        pair=[weighted_pearson(data['y'][mask,k],actual[mask,k]) for k in range(2)]
        refpair=[weighted_pearson(data['y'][mask,k],expected[mask,k]) for k in range(2)]
        assert np.max(np.abs(np.array(pair)-refpair))<1e-4
        result=dict(group=group,max_prediction_error=float(errors.max()),
                    fraction_above_1e_4=float(np.mean(errors>1e-4)),max_feature_error=max_feature_error,
                    streaming_scores=pair,batch_scores=refpair,microseconds_per_row=seconds*50)
        stats.append(result)
        if group==0: saved=(x.copy(),actual.copy())
        print(json.dumps(result),flush=True)
    for step,row in enumerate(saved[0][:1000]):
        value=model.predict(DataPoint(0,step,step>=99,row))
        if step>=99: np.testing.assert_array_equal(value,saved[1][step])
    summary=dict(rows_checked=80000,compile_seconds=compilation,sequences=stats,
                 warmup_reset_repeatability='passed',tree_export='passed',
                 projected_test_minutes=float(np.median([s['microseconds_per_row'] for s in stats]))*39.4/60)
    (stage/'verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='pilot');a=p.parse_args();verify(a.name)
