"""Global weighted head correction on the NEW learned TCN representation.

The correction folds into the existing head/skip weights, so neither a new
backbone nor extra per-row work is needed. Original-fit rows dominate the fit;
separate valid groups%4==0 add a masked component with a background loss floor.
"""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import json,time,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from submission8.helpers.data import RUN,Reader,normalizer,features,splits
from submission8.helpers.model import TemporalNet
from submission8.helpers.train import atomic_checkpoint


def train():
    source=RUN/'epoch_2.pt';report_path=RUN/'head_refit.json'
    digest=hashlib.sha256()
    for path in (source,RUN/'normalizer.npz',Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('data.py')):
        digest.update(path.read_bytes())
    fingerprint=digest.hexdigest()
    outputs=[RUN/'head_refit_full.pt',RUN/'head_refit_half.pt']
    if report_path.exists() and all(p.exists() for p in outputs):
        if json.loads(report_path.read_text())['fingerprint']==fingerprint:return
    torch.set_num_threads(4);threadpool_limits(1,user_api='blas')
    base=torch.load(source,map_location='cpu',weights_only=False)['ema'];norm=normalizer()
    net=TemporalNet();net.load_state_dict(base);net.eval();hidden=[None]
    def capture(module,inputs,output):hidden[0]=output.detach()
    hook=net.final_norm.register_forward_hook(capture)
    fit,holdout=splits();rng=np.random.default_rng(83201);groups=rng.permutation(fit)[:1024]
    tasks=[('train',int(g),int(rng.integers(20))) for g in groups]
    tasks += [('valid',int(g),int(rng.integers(20))) for g in np.arange(0,1873,4)]
    readers={};dimension=1+344+48;gram=np.zeros((2,dimension,dimension));rhs=np.zeros((2,dimension))
    counters={'train':0,'valid':0};started=time.perf_counter();ridge=.1
    def prepare(task):
        split,g,phase=task
        if split not in readers:readers[split]=Reader(split)
        x,y,mask=readers[split].read(g)
        return split,g,phase,features(x,norm),y,mask
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,tasks[0])
        for pos,task in enumerate(tasks):
            split,g,phase,f,y,mask=future.result()
            future=pool.submit(prepare,tasks[pos+1]) if pos+1<len(tasks) else None
            with torch.no_grad():prediction=net(torch.from_numpy(f[None]))[0].numpy()[0]
            h=hidden[0].numpy()[0];background=np.arange(99+phase,20000,20)
            if split=='train':rows=background;importance=np.full(len(rows),4.,np.float64)
            else:
                rows=np.union1d(background,np.flatnonzero(mask))
                importance=np.where(mask[rows],1.,2.).astype(np.float64)
            assert not np.any(rows<99)
            design=np.column_stack((np.ones(len(rows)),f[rows],h[rows])).astype(np.float64)
            residual=(y[rows]-prediction[rows]).astype(np.float64)
            with threadpool_limits(4,user_api='blas'):
                for k in range(2):
                    w=abs(y[rows,k].astype(np.float64))*importance
                    gram[k]+=design.T@(w[:,None]*design);rhs[k]+=design.T@(w*residual[:,k])
            counters[split]+=len(rows)
            if (pos+1)%64==0 or pos+1==len(tasks):
                event=dict(phase='global_new_network_head_fit',sequences=pos+1,total=len(tasks),
                    sampled_rows=counters.copy(),seconds=round(time.perf_counter()-started,1))
                (RUN/'head_refit_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
    coefficients=[];biases=[];mse_changes=[]
    for k in range(2):
        q=gram[k];r=rhs[k];weight=q[0,0];mx=q[0,1:]/weight;mr=r[0]/weight
        covariance=q[1:,1:]/weight-np.outer(mx,mx)
        scale=np.sqrt(np.maximum(np.diag(covariance),.01))
        signal=(r[1:]/weight-mx*mr)/scale
        beta=np.linalg.solve(covariance/scale[:,None]/scale[None,:]+ridge*np.eye(dimension-1),signal)
        coef=beta/scale;bias=mr-coef@mx;augmented=np.r_[bias,coef]
        change=float((augmented@q@augmented-2*augmented@r)/weight)
        assert change<=1e-8,change
        coefficients.append(coef);biases.append(bias);mse_changes.append(change)
    coefficients=np.asarray(coefficients);biases=np.asarray(biases)
    fold_errors=[]
    for fraction,path in zip((1.,.5),outputs):
        state={k:v.detach().clone() for k,v in base.items()}
        state['skip.weight']+=torch.from_numpy((fraction*coefficients[:,:344]).astype(np.float32))
        state['head.weight']+=torch.from_numpy((fraction*coefficients[:,344:]).astype(np.float32))
        state['head.bias']+=torch.from_numpy((fraction*biases).astype(np.float32))
        # Compare the actual folded network to the independent regression
        # expression on a complete causal context, not only sampled fit rows.
        checked=TemporalNet();checked.load_state_dict(state);checked.eval()
        with torch.no_grad():actual=checked(torch.from_numpy(f[None]))[0].numpy()[0]
        expected=prediction+fraction*(np.column_stack((f,h))@coefficients.T+biases)
        np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4)
        fold_errors.append(float(abs(actual-expected).max()))
        atomic_checkpoint(path,dict(model=state,correction_fraction=fraction,fingerprint=fingerprint))
    hook.remove()
    report=dict(fingerprint=fingerprint,source='Original-train epoch2 EMA of the new randomly initialized TCN',
        temporal_encoder_unchanged_during_refit=True,original_fit_groups=groups.tolist(),valid_fit_groups=np.arange(0,1873,4).tolist(),
        original_holdout_excluded=True,sampled_rows=counters,background_sample_period=20,
        original_row_loss_weight=.2,valid_scored_row_loss_weight=1.,valid_unscored_row_loss_weight=.1,
        sampling='Random per-sequence phase for original/background rows; all valid fitting scored rows; inclusion-probability correction in global moments',
        objective='Global |clip(y,-2,2)| weighted squared residual loss plus standardized ridge correction penalty; no per-sequence weight normalization',
        ridge=ridge,feature_count=dimension-1,feature_order='344 causal model inputs, 48 final normalized hidden values',
        correction_fractions=[1.,.5],fit_weighted_mse_changes=mse_changes,max_fold_errors=fold_errors,
        prediction_inputs_include_mask=False,selection_and_odd_audit_groups_used=False)
    np.savez_compressed(RUN/'head_refit_statistics.npz',gram=gram,rhs=rhs,coefficients=coefficients,biases=biases)
    report_path.write_text(json.dumps(report,indent=2));print(json.dumps(dict(phase='global_head_fit_complete',mse_changes=mse_changes,fold_errors=fold_errors)),flush=True)


if __name__=='__main__':
    torch.set_num_interop_threads(1);np.finfo(np.float32);np.finfo(np.float64);torch.set_flush_denormal(True)
    train()
