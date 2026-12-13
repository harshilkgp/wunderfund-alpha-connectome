"""Check four-forecast fitting/streaming arithmetic on real saved predictions.

This uses two existing models as test inputs. It does not tune the eventual
new-network candidate or touch odd audit groups.
"""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import json,importlib.util,numpy as np
from threadpoolctl import threadpool_limits
from submission8.helpers.joint import legacy_data,select_stacked,apply,legacy_calibrate
from utils import weighted_pearson
threadpool_limits(1)
folder=ROOT/'runs/v8_tcn/stacker_smoke';folder.mkdir(exist_ok=True)
base=legacy_data()
with np.load(ROOT/'runs/adapt_v6/final_validation.npz') as z:delta=z['fraction_1.0_ridge_1.0']
for g in np.arange(2,34,4):
    a,b=base['starts'][g:g+2]
    np.savez(folder/f'{g:05d}.npz',y=base['y'][a:b],scored=base['scored'][a:b],alternate=base['alternate'][a:b],
             second=(base['raw'][a:b]+np.float32(.25)*delta[a:b]).astype(np.float32))
candidates=select_stacked(folder,base,{'second':None},np.arange(2,34,4),np.full(2,-1.))
assert len(candidates)==1;config=candidates[0]
coef=np.asarray(config['stack_coef'],np.float32);bias=np.asarray(config['stack_bias'],np.float32)
assert np.isfinite(coef).all() and np.isfinite(bias).all() and abs(coef).max()<10
sys.path.insert(0,str(ROOT/'submission8'))
spec=importlib.util.spec_from_file_location('stacked_smoke',ROOT/'submission8/helpers/stacked_runtime.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);sys.path.pop(0)
ys=[];predictions=[];references=[];max_error=0.;count=0
for g in np.arange(34,66,4):
    a,b=base['starts'][g:g+2];old=base['raw'][a:b];new=(old+np.float32(.25)*delta[a:b]).astype(np.float32)
    expected=apply(new,old,config);actual=np.zeros_like(expected)
    for j in range(len(old)):
        mod.combine(new[j],old[j],coef,bias,np.asarray(config['scales'],np.float32),np.asarray(config['powers'],np.float32),actual[j])
    np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=2e-5)
    max_error=max(max_error,float(abs(actual-expected).max()));count+=len(old)
    keep=base['scored'][a:b];ys.append(base['y'][a:b][keep]);predictions.append(actual[keep]);references.append(legacy_calibrate(old)[keep])
y=np.concatenate(ys);p=np.concatenate(predictions);r=np.concatenate(references)
report=dict(fit_groups=np.arange(2,34,4).tolist(),check_groups=np.arange(34,66,4).tolist(),rows=count,
            odd_audit_groups_used=False,max_vector_stream_error=max_error,config=config,
            check_targets=[weighted_pearson(y[:,k],p[:,k]) for k in range(2)],
            reference_targets=[weighted_pearson(y[:,k],r[:,k]) for k in range(2)])
(folder/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
