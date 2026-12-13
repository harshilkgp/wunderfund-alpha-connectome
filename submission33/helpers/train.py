"""Fit a regularized residual on causal CNN features, using fitting rows only."""
from pathlib import Path
import sys,threading
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission33.helpers.core import *
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import psutil


def main():
    threadpool_limits(4);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    if (RUN/'training_complete.json').exists():return
    records=json.loads((BASE/'cache_plan.json').read_text())['records'];local=threading.local();folder=RUN/'fit_features';folder.mkdir(exist_ok=True)
    with np.load(BASE/'fit_statistics.npz') as z:beta=float(z['beta'][1]);bias=float(z['bias'][1])
    def work(r):
        torch.set_flush_denormal(True);name=f"{r['source']}_{r['group']:05d}.npz"
        with np.load(BASE/'fit_sequences'/name) as z:d={k:z[k] for k in ('rows','teacher','source','y')}
        path=folder/name
        if path.exists():
            with np.load(path) as z:f=z['f']
        else:
            if not hasattr(local,'encoder'):local.encoder=Encoder()
            with np.load(CNN/'fit_sequences'/name) as z:features={k:z[k] for k in ('h5','cnn_current')}
            f=local.encoder.cached(features,d['rows']);np.savez(path,f=f)
        return f,d
    gram=np.zeros((392,392));rhs=np.zeros(392);sumf=np.zeros(392);sumt=0.;total=0.;n=0;start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={i:pool.submit(work,r) for i,r in enumerate(records[:6])}
        for i,r in enumerate(records):
            f,d=tasks.pop(i).result()
            if i+6<len(records):tasks[i+6]=pool.submit(work,records[i+6])
            f=f.astype(np.float64);y=d['y'][:,1].astype(np.float64);p=d['teacher'][:,1].astype(np.float64);active=(abs(p)<2).astype(np.float64)
            target=active/(active+.02)*(beta*y+bias-p);w=d['source'].astype(np.float64)*abs(y)*(active+.02);weighted=f*np.sqrt(w[:,None])
            gram+=weighted.T@weighted;rhs+=f.T@(w*target);sumf+=f.T@w;sumt+=np.dot(w,target);total+=w.sum();n+=len(f)
            if (i+1)%128==0 or i+1==len(records):event('cnn_state_fit_moments',sequences=i+1,total=len(records),rows=n,seconds=round(time.perf_counter()-start,1))
    mean=sumf/total;mt=sumt/total;centered=gram/total-np.outer(mean,mean);cross=rhs/total-mean*mt;std=np.sqrt(np.maximum(np.diag(centered),.0025))
    g=centered/std[:,None]/std[None,:];rr=cross/std;np.savez(RUN/'fit_statistics.npz',gram=g,rhs=rr,mean=mean,std=std,target_mean=mt)
    families=dict(latent=np.arange(48),temporal=np.r_[np.arange(48),np.arange(160,384)],full=np.arange(392));names=[]
    for family,ix in families.items():
        for ridge in (.001,.01,.1,1.):
            coef=np.zeros(392);coef[ix]=np.linalg.solve(1.1*g[np.ix_(ix,ix)]+ridge*np.eye(len(ix)),rr[ix])/std[ix]
            intercept=mt/1.1-np.dot(mean,coef);name=f'{family}_ridge{ridge:g}';names.append(name)
            np.savez(RUN/f'{name}.npz',coef=coef.astype(np.float32),bias=np.float32(intercept))
    report=dict(names=names,rows=n,sequences=len(records),original_sequences=1024,valid_fit_sequences=469,anchor=.1,beta=beta,bias=bias,
        selection_or_audit_labels=False,all_neural_weights_frozen=True,target0_unchanged=True,seconds=time.perf_counter()-start)
    (RUN/'training_complete.json').write_text(json.dumps(report,indent=2));event('cnn_state_training_complete',**report)


if __name__=='__main__':main()
