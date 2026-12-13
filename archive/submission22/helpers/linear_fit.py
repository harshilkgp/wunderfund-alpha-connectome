"""Exact weighted linear solve for the frozen-parent correlation surrogate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from threadpoolctl import threadpool_limits
from scipy.linalg import cho_factor,cho_solve
import psutil

LAMBDAS=(.0001,.001,.01)


def main():
    if (RUN/'linear_fits.npz').exists():event('analytic_linear_already_complete');return
    threadpool_limits(4)
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:p.cpu_affinity(cores)
    plan=json.loads((RUN/'cache_plan.json').read_text());n=plan['fit_rows'];original=plan['original_fit_rows']
    q=np.load(DATA/'train_cache/x.npy',mmap_mode='r');h=np.load(RUN/'train_cache/hidden.npy',mmap_mode='r')
    teacher=np.load(RUN/'train_cache/base.npy',mmap_mode='r');yy=np.load(DATA/'train_cache/y.npy',mmap_mode='r')
    y=np.array(yy[:n],np.float64);base=np.array(teacher[:n],np.float64);clipped=np.clip(base,-2,2)
    sources=np.stack((np.r_[np.ones(original),np.zeros(n-original)],np.array(np.load(DATA/'focused_weights.npy'),np.float64)))
    betas=[];biases=[]
    for source in sources:
        w=source[:,None]*abs(y);mass=w.sum(0);my=(w*y).sum(0)/mass;mp=(w*clipped).sum(0)/mass
        vp=(w*(clipped-mp)**2).sum(0)/mass;cov=(w*(clipped-mp)*(y-my)).sum(0)/mass
        beta=vp/cov;bias=mp-beta*my;assert np.isfinite(beta).all() and (beta>0).all()
        betas.append(beta);biases.append(bias)
    normalization=RUN/'fit_normalizer.npz'
    if not normalization.exists():normalization=RUN/'normalizer.npz'
    complete=RUN/'fit_cache_complete.json'
    if not complete.exists():complete=RUN/'cache_complete.json'
    with np.load(normalization) as z:mean=z['mean'];std=z['std']
    identity=json.loads(complete.read_text())['fingerprint']
    digest=hashlib.sha256(identity.encode()+mean.tobytes()+std.tobytes()+
                          (DATA/'focused_weights.npy').read_bytes()+b'linear-active-.02-v1').hexdigest()
    cp=RUN/'linear_gram_checkpoint.npz';gram=np.zeros((2,2,DIM+1,DIM+1));rhs=np.zeros((2,2,DIM+1));done=0
    if cp.exists():
        with np.load(cp) as z:
            assert str(z['fingerprint'].item())==digest;gram=z['gram'];rhs=z['rhs'];done=int(z['rows'])
    start=time.perf_counter();batch=8192
    for a in range(done,n,batch):
        b=min(a+batch,n);features=pack(np.array(q[a:b],np.float32),np.array(h[a:b],np.float32),np.array(teacher[a:b],np.float32))
        z=np.clip((features-mean)/std,-8,8).astype(np.float64)
        x=np.column_stack((z,np.ones(b-a)));active=abs(base[a:b])<2
        for si in (0,1):
            if si==0 and a>=original:continue
            w=sources[si,a:b,None]*abs(y[a:b]);desired=y[a:b]*betas[si]+biases[si]-base[a:b]
            for k in (0,1):
                ww=w[:,k]*(active[:,k]+.02)
                gram[si,k]+=x.T@(x*ww[:,None])
                rhs[si,k]+=x.T@(w[:,k]*active[:,k]*desired[:,k])
        if ((a//batch)+1)%32==0 or b==n:
            tmp=cp.with_suffix('.tmp.npz');np.savez(tmp,gram=gram,rhs=rhs,rows=np.asarray(b),fingerprint=np.asarray(digest));atomic_replace(tmp,cp)
            event('analytic_linear_moments',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
            # Release mapped pages between bounded chunks; the feature and
            # normal-equation arrays above are independent copies.
            q._mmap.close();h._mmap.close()
            q=np.load(DATA/'train_cache/x.npy',mmap_mode='r')
            h=np.load(RUN/'train_cache/hidden.npy',mmap_mode='r')
    fits={};names=[]
    for si,source in enumerate(('original','focused')):
        for ridge in LAMBDAS:
            name=f'linear_{source}_ridge{ridge:g}';coefs=[]
            for k in (0,1):
                g=(gram[si,k]+gram[si,k].T)*.5;penalty=ridge*np.maximum(g.diagonal(),.001);penalty[-1]=1e-10
                g=g.copy();g.flat[::DIM+2]+=penalty
                coef=cho_solve(cho_factor(g,lower=True,check_finite=True),rhs[si,k]);assert np.isfinite(coef).all();coefs.append(coef)
            fits[name]=np.asarray(coefs,np.float32);names.append(name)
    np.savez(RUN/'linear_fits.npz',names=np.asarray(names),**fits)
    report=dict(rows=n,original_rows=original,source_choices=['original','focused'],ridge_grid=list(LAMBDAS),
                coefficients_per_target=DIM+1,beta=np.asarray(betas).tolist(),bias=np.asarray(biases).tolist(),
                objective='Full-population frozen clipped-parent Pearson-gradient target; active+.02 Gram weights; active-only RHS',
                selection_or_audit_labels_used=False)
    (RUN/'linear_fit_complete.json').write_text(json.dumps(report,indent=2));event('analytic_linear_complete',rows=n,candidates=len(names))


if __name__=='__main__':main()
