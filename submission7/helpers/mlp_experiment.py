"""Mixed-sequence residual MLP pilot using only supplied train labels."""
from pathlib import Path
import sys, os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import json,time
from threadpoolctl import threadpool_limits
from utils import weighted_pearson
RUN=ROOT/'runs/v7_mlp'; CACHE=ROOT/'runs/boosted_v6'

def forward(x,p):
    a=np.maximum(x@p[0]+p[1],0);b=np.maximum(a@p[2]+p[3],0)
    return b@p[4]+p[5],a,b

def main():
    threadpool_limits(2);RUN.mkdir(exist_ok=True,parents=True); rng=np.random.default_rng(7019)
    paths=sorted((CACHE/'train').glob('*.npz'))
    train={k:np.concatenate([np.load(p)[k] for p in paths]) for k in ('x','y','raw')}
    valid=[]
    for path in sorted((CACHE/'valid').glob('*.npz')):
        with np.load(path) as d:valid.append({k:d[k][d['scored']] for k in ('x','y','raw','old')})
    valid={k:np.concatenate([d[k] for d in valid]) for k in valid[0]}
    mu=train['x'].mean(0);sd=np.maximum(train['x'].std(0),.03)
    x=np.clip((train['x']-mu)/sd,-6,6);v=np.clip((valid['x']-mu)/sd,-6,6)
    y=train['y'];res=y-train['raw'];w=np.abs(y);w/=w.mean(0)
    del train
    sizes=[x.shape[1],64,32,2]
    p=[]
    for i in range(3):
        p.extend([(rng.standard_normal((sizes[i],sizes[i+1]))*np.sqrt(2/sizes[i])).astype(np.float32),np.zeros(sizes[i+1],np.float32)])
    p[4]*=.01
    m=[np.zeros_like(a) for a in p];vv=[np.zeros_like(a) for a in p];ema=[a.copy() for a in p]
    updates=0;best=-1;log=[];start=time.perf_counter()
    base=[weighted_pearson(valid['y'][:,k],valid['old'][:,k]) for k in range(2)]
    for epoch in range(40):
        order=rng.permutation(len(x));lr=.001*(.2+.8*(1-epoch/40))
        for off in range(0,len(order),1024):
            idx=order[off:off+1024];xx=x[idx];out,a,b=forward(xx,p)
            err=(out-res[idx])*w[idx]/len(idx)
            grad=[None]*6;grad[4]=b.T@err;grad[5]=err.sum(0)
            g=(err@p[4].T)*(b>0);grad[2]=a.T@g;grad[3]=g.sum(0)
            g=(g@p[2].T)*(a>0);grad[0]=xx.T@g;grad[1]=g.sum(0)
            updates+=1
            for j in range(6):
                if j%2==0:grad[j]+=1e-4*p[j]
                m[j]=.9*m[j]+.1*grad[j];vv[j]=.999*vv[j]+.001*grad[j]*grad[j]
                p[j]-=lr*(m[j]/(1-.9**updates))/(np.sqrt(vv[j]/(1-.999**updates))+1e-8)
                ema[j]=.99*ema[j]+.01*p[j]
        if epoch%2==0 or epoch==39:
            pred=np.concatenate([forward(v[i:i+4096],ema)[0] for i in range(0,len(v),4096)])
            target=[]
            for k in range(2):
                opts=[]
                for blend in (0.,.1,.25,.5,.75,1.):
                    raw=valid['raw'][:,k]+blend*pred[:,k]
                    z=(1.5 if k==0 else 1)*np.sign(raw)*abs(raw)**(1 if k==0 else .85)
                    opts.append((weighted_pearson(valid['y'][:,k],z),blend))
                score,blend=max(opts);target.append(dict(score=score,blend=blend,gain=score-base[k]))
            record=dict(epoch=epoch,targets=target,seconds=time.perf_counter()-start);log.append(record)
            score=np.mean([t['score'] for t in target])
            if score>best:
                best=score;np.savez(RUN/'model.npz',mu=mu,sd=sd,**{f'p{i}':a for i,a in enumerate(ema)})
                (RUN/'best.json').write_text(json.dumps(record,indent=2))
            print(json.dumps(record),flush=True)
    (RUN/'training.json').write_text(json.dumps(dict(rows=len(x),groups=len(paths),baseline=base,log=log),indent=2))

if __name__=='__main__':main()
