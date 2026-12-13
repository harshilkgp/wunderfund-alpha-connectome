from pathlib import Path
import sys,os,json,importlib.util,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from submission8.helpers.model import TemporalNet,DILATIONS
from submission8.helpers.data import RUN,normalizer,features,Reader
from utils import DataPoint,weighted_pearson


def arrays(state,norm):
    s={k:v.detach().cpu().numpy() for k,v in state.items()};c=s['embed.bias'].size
    conv=np.stack([np.concatenate([s[f'blocks.{i}.conv.weight'][:,:,0],s[f'blocks.{i}.conv.weight'][:,:,1]],axis=1) for i in range(6)])
    return dict(mean=norm['mean'],std=norm['std'],embed=s['embed.weight'],bembed=s['embed.bias'],
        conv=conv,bconv=np.stack([s[f'blocks.{i}.conv.bias'] for i in range(6)]),
        lnw=np.stack([s[f'blocks.{i}.norm.weight'] for i in range(6)]+[s['final_norm.weight']]),
        lnb=np.stack([s[f'blocks.{i}.norm.bias'] for i in range(6)]+[s['final_norm.bias']]),
        head=s['head.weight'],bhead=s['head.bias'],skip=s['skip.weight'],bskip=s['skip.bias'],
        scales=np.ones(2,np.float32),powers=np.ones(2,np.float32),dilations=np.array(DILATIONS,np.int32),
        offsets=np.r_[0,np.cumsum(DILATIONS[:-1])].astype(np.int32))


def load_runtime(path):
    spec=importlib.util.spec_from_file_location('tcn_streaming',ROOT/'submission8/helpers/runtime.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.PredictionModel(path)


def check(state,norm,name='pilot',config=None):
    torch.set_num_threads(1);stage=RUN/name;stage.mkdir(exist_ok=True,parents=True)
    weights=arrays(state,norm)
    if config is not None:
        for key in ('scales','powers'):weights[key]=np.asarray(config[key],np.float32)
    path=stage/'weights.npz';np.savez(path,**weights)
    model=TemporalNet();model.load_state_dict(state);model.eval()
    reader=Reader('valid');x,y,mask=reader.read(2);f=features(x,norm)
    with torch.no_grad():
        full=model(torch.from_numpy(f[None]))[0].numpy()[0]
        chunks=[];cache=None
        for start in range(0,20000,512):
            p,cache=model(torch.from_numpy(f[None,start:start+512]),cache);chunks.append(p.numpy()[0])
        np.testing.assert_allclose(np.concatenate(chunks),full,atol=2e-5,rtol=2e-5)
        changed=f.copy();changed[1000:]=np.random.default_rng(801).normal(size=changed[1000:].shape)
        prefix=model(torch.from_numpy(changed[None]))[0].numpy()[0,:1000]
        np.testing.assert_array_equal(prefix,full[:1000])
    raw_changed=x.copy();raw_changed[1000:]=np.random.default_rng(802).normal(size=raw_changed[1000:].shape)
    np.testing.assert_array_equal(features(raw_changed,norm)[:1000],f[:1000])
    full=(weights['scales']*np.sign(full)*abs(full)**weights['powers']).astype(np.float32)
    streamed=load_runtime(path)
    for j,row in enumerate(x[:100]):streamed.predict(DataPoint(-1,j,j>=99,row))
    actual=np.zeros_like(full);start=time.perf_counter()
    for j,row in enumerate(x):
        p=streamed.predict(DataPoint(2,j,j>=99,row))
        if j<99:assert p is None
        else:
            assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
    us=(time.perf_counter()-start)/20000*1e6
    error=float(np.max(np.abs(actual[99:]-full[99:])))
    np.testing.assert_allclose(actual[99:],full[99:],atol=2e-4,rtol=2e-4)
    for j,row in enumerate(x[:1500]):
        p=streamed.predict(DataPoint(7,j,j>=99,row))
        if j>=99:np.testing.assert_array_equal(p,actual[j])
    result=dict(rows=20000,max_stream_error=error,chunk_equivalence='passed',future_perturbation='passed',
        raw_feature_causality='passed',reset_repeatability='passed',microseconds_per_row=us,projected_callback_minutes=us*39.4/60,
        official=[weighted_pearson(y[mask,k],actual[mask,k]) for k in range(2)],
        runtime_limitation='Windows one-thread callback timing; server time not measured')
    (stage/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    return result
