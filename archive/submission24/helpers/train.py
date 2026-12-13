"""Solve numerator/denominator moments with one shared weighted Gram matrix."""
from pathlib import Path
import sys,shutil,psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission24.helpers.core import *
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits


def main():
    if (RUN/'fits.npz').exists():event('moment_ratio_already_fit');return
    threadpool_limits(4)
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:p.cpu_affinity(cores)
    plan=json.loads((OLD/'cache_plan.json').read_text());n=plan['fit_rows']
    shutil.copy2(OLD/'cache_plan.json',RUN/'cache_plan.json');shutil.copy2(OLD/'cache_complete.json',RUN/'cache_complete.json')
    with np.load(OLD/'fit_normalizer.npz') as z:mean=z['mean'];std=z['std']
    fixed=json.loads((OLD/'linear_fit_complete.json').read_text());beta=np.asarray(fixed['beta'][1]);bias=np.asarray(fixed['bias'][1])
    q=np.load(DATA/'train_cache/x.npy',mmap_mode='r');h=np.load(OLD/'train_cache/hidden.npy',mmap_mode='r')
    pp=np.load(OLD/'train_cache/base.npy',mmap_mode='r');yy=np.load(DATA/'train_cache/y.npy',mmap_mode='r')
    source=np.load(DATA/'focused_weights.npy',mmap_mode='r')
    gram=np.zeros((DIM+1,DIM+1));rhs=np.zeros((DIM+1,4));done=0;cp=RUN/'gram_checkpoint.npz'
    if cp.exists():
        with np.load(cp) as z:gram=z['gram'];rhs=z['rhs'];done=int(z['rows'])
    start=time.perf_counter();batch=8192
    for a in range(done,n,batch):
        b=min(a+batch,n)
        base=np.array(pp[a:b],np.float64);y=np.array(yy[a:b],np.float64);active=(abs(base)<2)
        f=pack(np.array(q[a:b],np.float32),np.array(h[a:b],np.float32),base.astype(np.float32))
        z=np.clip((f-mean)/std,-8,8).astype(np.float64);x=np.column_stack((z,np.ones(b-a)))
        numerator=abs(y)*active*(y*beta+bias-base);denominator=abs(y)*(active+.02)
        target=np.column_stack((numerator,denominator));w=np.asarray(source[a:b],np.float64)
        gram+=x.T@(x*w[:,None]);rhs+=x.T@(target*w[:,None])
        if ((a//batch)+1)%32==0 or b==n:
            tmp=cp.with_suffix('.tmp.npz');np.savez(tmp,gram=gram,rhs=rhs,rows=np.asarray(b));atomic_replace(tmp,cp)
            event('moment_ratio_sufficient_statistics',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
            q._mmap.close();h._mmap.close();q=np.load(DATA/'train_cache/x.npy',mmap_mode='r');h=np.load(OLD/'train_cache/hidden.npy',mmap_mode='r')
    fits={};names=[];g=(gram+gram.T)*.5
    for ridge in (.0001,.001,.01):
        penalty=ridge*np.maximum(g.diagonal(),.001);penalty[-1]=1e-10
        gg=g.copy();gg.flat[::DIM+2]+=penalty
        coef=cho_solve(cho_factor(gg,lower=True),rhs).T.astype(np.float32);assert np.isfinite(coef).all()
        name=f'moment_focused_ridge{ridge:g}';fits[name]=coef;names.append(name)
    np.savez(RUN/'fits.npz',names=np.asarray(names),**fits)
    d=dict(rows=n,original_fit_sequences=9546,valid_fit_sequences=469,features=DIM,outputs=4,
           numerator='E[|Y| active (betaY+bias-parent)|X]',denominator='E[|Y| (active+.02)|X]',
           correction='numerator/max(denominator,.15), zero for initially saturated parent predictions',
           beta=beta.tolist(),bias=bias.tolist(),ridge_grid=[.0001,.001,.01],denominator_floor=.15,
           row_weights='Input-only fitting propensity weights; supplied fitting-mask weights on validfit',
           inference_labels_or_mask=False,selection_or_audit_labels_fitted=False)
    (RUN/'training_complete.json').write_text(json.dumps(d,indent=2));event('moment_ratio_fit_complete',rows=n)


if __name__=='__main__':main()
