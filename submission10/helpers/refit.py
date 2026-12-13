"""Anchor a new linear readout to the original encoder, using disjoint fit rows."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet
from submission10.helpers.data import RUN,Reader,features,normalizer
from submission10.helpers.train import save


def status(**extra):
    report=dict(phase='anchored_linear_readout_fit',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    (RUN/'refit_status.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


def solve(q,r,ridge):
    coef=[];bias=[]
    for k in range(2):
        total=q[k,0,0];mx=q[k,0,1:]/total;my=r[k,0]/total
        cov=q[k,1:,1:]/total-np.outer(mx,mx);std=np.sqrt(np.maximum(np.diag(cov),.05**2))
        beta=np.linalg.solve(cov/std[:,None]/std[None,:]+ridge*np.eye(len(std)),(r[k,1:]/total-mx*my)/std)
        co=beta/std;coef.append(co);bias.append(my-co@mx)
    return np.asarray(coef),np.asarray(bias)


def main():
    if (RUN/'refit_complete.json').exists():print('Anchored readout fit already complete.',flush=True);return
    threadpool_limits(limits=4,user_api='blas');torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    base=torch.load(RUN/'epoch_2.pt',map_location='cpu',weights_only=False);cfg=base['config'];model=SpectralNet(**cfg)
    model.load_state_dict(base['ema']);model.eval();norm=normalizer();latent={}
    def capture(module,args,out):latent['value']=out.detach().numpy()[0].copy()
    hook=model.norm.register_forward_hook(capture)
    plan=json.loads((ROOT/'runs/v9_recurrent/cache_plan.json').read_text())['records']
    width=cfg['channels']+cfg['features'];q=np.zeros((2,width+1,width+1));r=np.zeros((2,width+1));completed=0;rows_seen=0
    digest=hashlib.sha256((RUN/'epoch_2.pt').read_bytes()+json.dumps(cfg,sort_keys=True).encode()+b'anchored-readout-v1').hexdigest()
    path=RUN/'refit_statistics.npz'
    if path.exists():
        with np.load(path) as z:
            assert str(z['fingerprint'].item())==digest;q=z['gram'];r=z['rhs'];completed=int(z['completed']);rows_seen=int(z['rows'])
    readers={}
    def prepare(item):
        torch.set_flush_denormal(True);source=item['source']
        if source not in readers:readers[source]=Reader(source)
        x,y,mask=readers[source].read(item['group']);n=512 if source=='train' else 2048
        seed=100620+item['group']+(1_000_000 if source=='valid' else 0)
        rows=np.sort(np.random.default_rng(seed).choice(np.arange(99,20000),n,replace=False))
        weight=np.full(n,.5,np.float64) if source=='train' else (.1+.9*mask[rows]).astype(np.float64)
        return features(x,norm),y[rows],weight,rows
    start=time.perf_counter();last=None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,plan[completed]) if completed<len(plan) else None
        for pos in range(completed,len(plan)):
            f,y,source_weight,rows=future.result()
            if pos+1<len(plan):future=pool.submit(prepare,plan[pos+1])
            with torch.no_grad():pred=model(torch.from_numpy(f[None]),return_states=False)[0].numpy()[0,rows].copy()
            ff=np.column_stack((latent['value'][rows//cfg['stride']],f[rows])).astype(np.float64)
            x=np.column_stack((np.ones(len(rows)),ff));residual=y.astype(np.float64)-pred;w=source_weight[:,None]*abs(y.astype(np.float64))
            for k in range(2):q[k]+=x.T@(w[:,k,None]*x);r[k]+=x.T@(w[:,k]*residual[:,k])
            rows_seen+=len(rows);last=(f,rows,ff,pred)
            if (pos+1)%16==0 or pos+1==len(plan):
                tmp=path.with_suffix('.tmp.npz');np.savez(tmp,fingerprint=np.asarray(digest),gram=q,rhs=r,completed=np.asarray(pos+1),rows=np.asarray(rows_seen));os.replace(tmp,path)
                elapsed=time.perf_counter()-start;status(groups=pos+1,total=len(plan),rows=rows_seen,seconds=round(elapsed,1),
                  remaining_minutes=round(elapsed/(pos-completed+1)*(len(plan)-pos-1)/60,1))
    # A resumed complete statistics pass needs one fit-only reference example.
    if last is None:
        f,y,source_weight,rows=prepare(plan[-1])
        with torch.no_grad():pred=model(torch.from_numpy(f[None]),return_states=False)[0].numpy()[0,rows].copy()
        ff=np.column_stack((latent['value'][rows//cfg['stride']],f[rows])).astype(np.float64);last=(f,rows,ff,pred)
    hook.remove();variants=[]
    for ridge in (.1,1.):
        coefficient,bias=solve(q,r,ridge)
        for fraction in (.5,1.):
            state={k:v.clone() for k,v in base['ema'].items()};c=cfg['channels']
            state['head.weight']+=torch.from_numpy((fraction*coefficient[:,:c]).astype(np.float32))
            state['skip.weight']+=torch.from_numpy((fraction*coefficient[:,c:]).astype(np.float32))
            state['head.bias']+=torch.from_numpy((fraction*bias).astype(np.float32))
            net=SpectralNet(**cfg);net.load_state_dict(state);net.eval();f,rows,ff,pred=last
            with torch.no_grad():actual=net(torch.from_numpy(f[None]),return_states=False)[0].numpy()[0,rows]
            expected=pred+fraction*(ff@coefficient.T+bias);error=float(abs(actual-expected).max());assert error<2e-4,error
            name=f'refit_ridge{ridge:g}_fraction{fraction:g}';save(RUN/(name+'.pt'),dict(model=state,config=cfg,
              source='Fixed original-pass2EMA encoder; original640fit and469valid%4==0 only; no selection/audit labels',
              ridge=ridge,fraction=fraction,fit_rows=rows_seen,feature_std_floor=.05,folded_readout_error=error))
            variants.append(dict(name=name,ridge=ridge,fraction=fraction,folded_readout_error=error))
    report=dict(base='Fixed original-pass2EMA',source_fingerprint=digest,rows=rows_seen,features=width,
      original_source_weight=.5,valid_source_weight='0.1+0.9mask',variants=variants,
      inference_cost='Unchanged: residual ridge coefficients folded into existing head/skip weights and bias',
      original_holdout_and_selection_and_audit_excluded=True)
    (RUN/'refit_complete.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(phase='anchored_readout_fit_complete',**report)),flush=True)


if __name__=='__main__':main()
