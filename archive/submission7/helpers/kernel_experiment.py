"""Train-only interaction residual; selection never uses odd validation groups."""
from pathlib import Path
import sys, os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import numpy as np
import json, time
from threadpoolctl import threadpool_limits
from utils import weighted_pearson

RUN=ROOT/'runs/v7_kernel'
CACHE=ROOT/'runs/boosted_v6'

def transform(x,mu,sd,pc):
    z=np.clip((x-mu)/sd,-6,6)
    q=z@pc
    pieces=[np.ones((len(x),1),np.float32),z]
    pieces.extend([z[:,:240]*np.clip(x[:,242+k:243+k],-2,2) for k in range(2)])
    pieces.extend([q[:,i:i+1]*q[:,i:] for i in range(q.shape[1])])
    return np.concatenate(pieces,axis=1)

def main():
    threadpool_limits(2); RUN.mkdir(exist_ok=True,parents=True)
    paths=sorted((CACHE/'train').glob('*.npz'))
    data={k:np.concatenate([np.load(p)[k] for p in paths]) for k in ('x','y','raw')}
    x=data['x']; mu=x.mean(0); sd=np.maximum(x.std(0),.02)
    z=np.clip((x-mu)/sd,-6,6)
    c=z.T@z/len(z); ev,vec=np.linalg.eigh(c)
    pc=(vec[:,-16:]/np.sqrt(np.maximum(ev[-16:],.05))).astype(np.float32)
    del z,c
    f=transform(x[:1],mu,sd,pc); dim=f.shape[1]
    a=np.zeros((2,dim,dim)); b=np.zeros((2,dim)); started=time.perf_counter()
    for offset in range(0,len(x),2048):
        sl=slice(offset,offset+2048); f=transform(x[sl],mu,sd,pc)
        for k in range(2):
            w=np.abs(data['y'][sl,k]); fw=f*np.sqrt(w[:,None])
            a[k]+=fw.T@fw; b[k]+=f.T@(w*(data['y'][sl,k]-data['raw'][sl,k]))
    coefs={}
    for penalty in (.001,.01,.1,1.,10.):
        cc=[]
        for k in range(2):
            s=np.sqrt(np.maximum(a[k].diagonal(),1e-9))
            aa=a[k]/s[:,None]/s[None,:]; aa.flat[::dim+1]+=penalty; aa[0,0]-=penalty
            cc.append(np.linalg.solve(aa,b[k]/s)/s)
        coefs[str(penalty)]=np.array(cc,np.float32).T
    np.savez(RUN/'models.npz',mu=mu,sd=sd,pc=pc,**coefs)
    print(json.dumps(dict(trained=len(x),dim=dim,seconds=time.perf_counter()-started)),flush=True)
    del data,x,a,b
    records=[]
    for p in sorted((CACHE/'valid').glob('*.npz')):
        with np.load(p) as d:
            mask=d['scored']; xx=d['x'][mask]; y=d['y'][mask]; raw=d['raw'][mask]; old=d['old'][mask]
            ff=transform(xx,mu,sd,pc)
            record=dict(y=y,raw=raw,old=old,group=np.full(len(y),int(p.stem)))
            for key,coef in coefs.items():record[key]=ff@coef
            records.append(record)
    data={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    result=dict(training_sequences=len(paths),training_rows=64*len(paths),features=dim,selection_sequences=len(records),targets=[])
    for k in range(2):
        old=weighted_pearson(data['y'][:,k],data['old'][:,k]); best=(-1,None)
        for key in coefs:
            for blend in (0.,.1,.25,.5,1.):
                rr=data['raw'][:,k]+blend*data[key][:,k]
                pp=(1.5 if k==0 else 1)*np.sign(rr)*abs(rr)**(1 if k==0 else .85)
                score=weighted_pearson(data['y'][:,k],pp)
                if score>best[0]:best=(score,dict(penalty=key,blend=blend))
        result['targets'].append(dict(baseline=old,score=best[0],config=best[1],gain=best[0]-old))
    (RUN/'pilot.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
