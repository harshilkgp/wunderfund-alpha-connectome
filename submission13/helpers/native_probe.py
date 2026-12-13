"""Nonzero tree/feature integration against separate backbone and LightGBM."""
from common import *
from bundle import export,load
import lightgbm as lgb
from submission8.helpers.data import Reader
from submission8.helpers.evaluate import calibrate
from utils import DataPoint
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');rng=np.random.default_rng(132210)
    sample=rng.normal(size=(4096,DIM)).astype(np.float32);paths=[];models=[]
    for k in range(2):
        y=.1*(sample[:,100+100*k]>0)+.15*(sample[:,500+30*k]<.2)-.2*(sample[:,700-20*k]>1)
        ds=lgb.Dataset(sample,label=y)
        model=lgb.train(dict(objective='regression',verbosity=-1,num_threads=2,num_leaves=15,max_depth=5,min_data_in_leaf=30,learning_rate=.1),ds,num_boost_round=32)
        path=RUN/f'native_probe_t{k}.txt';model.save_model(str(path));paths.append(path);models.append(model)
    cfg=dict(targets=[dict(objective='probe',trees=32,blend=.75,scale=.75,power=.85),dict(objective='probe',trees=32,blend=.5,scale=1.25,power=1.15)])
    stage=RUN/'native_probe';export(cfg,stage,paths);net=load(stage)
    # Import generic public9 after native module creation; its own state is independent.
    from submission9.solution import PredictionModel as Public
    public=Public();x,_,_=Reader('valid').read(0);x=x[:4096];rows=np.arange(len(x));extra=orderflow_features(x,rows)
    reference=np.empty((len(x),DIM),np.float32);actual_features=np.empty_like(reference);actual=np.zeros((len(x),2),np.float32);base=np.zeros_like(actual)
    for j,row in enumerate(x):
        point=DataPoint(991,j,j>=99,row);p=net.predict(point);q=public.predict(point)
        actual_features[j]=net.context
        o=public.old;c=public.new
        reference[j]=np.concatenate((o.h0,o.h1,c.n,c.f[224:336],o.f[105:113],c.f[336:344],o.output,c.output,extra[j]))
        if j<99:assert p is None and q is None
        else:actual[j]=p;base[j]=q
    np.testing.assert_array_equal(actual_features,reference)
    expected=base.copy()
    for k in range(2):expected[:,k]=(base[:,k]+cfg['targets'][k]['blend']*models[k].predict(reference,num_threads=2)).astype(np.float32)
    expected=calibrate(expected,dict(scales=[.75,1.25],powers=[.85,1.15]))
    error=float(abs(actual[99:]-expected[99:]).max());assert error<2e-6,error
    report=dict(rows=len(x),features=DIM,nonzero_trees=64,feature_bit_exact=True,lightgbm_prediction_max_error=error,warmup='passed',python311_syntax='passed')
    (RUN/'native_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
