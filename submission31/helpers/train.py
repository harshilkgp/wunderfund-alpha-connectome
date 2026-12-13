"""Fit an anchored Pearson-gradient correction using fit rows only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission31.helpers.core import *
from threadpoolctl import threadpool_limits
import psutil


def main():
    threadpool_limits(4);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    if (RUN/'training_complete.json').exists():return
    data={k:np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','base','y','source')};n=len(data['q']);net=head26();start=time.perf_counter()
    hpath=RUN/'hidden.npy';tpath=RUN/'teacher.npy'
    if not (RUN/'hidden_complete.json').exists():
        hh=np.lib.format.open_memmap(hpath,mode='w+',dtype=np.float32,shape=(n,32));teacher=np.lib.format.open_memmap(tpath,mode='w+',dtype=np.float32,shape=(n,))
        for a in range(0,n,4096):
            b=min(a+4096,n);h,pred=hidden(net,np.array(data['q'][a:b]));hh[a:b]=h;teacher[a:b]=data['base'][a:b,1]+.25*pred[:,1]
        hh.flush();teacher.flush();hh._mmap.close();teacher._mmap.close();(RUN/'hidden_complete.json').write_text(json.dumps(dict(rows=n)))
    h=np.load(hpath,mmap_mode='r');teacher=np.array(np.load(tpath,mmap_mode='r'),np.float64);y=np.array(data['y'][:,1],np.float64)
    source=np.array(data['source'],np.float64);w=source*abs(y);clipped=np.clip(teacher,-2,2);sw=w.sum();my=np.dot(w,y)/sw;mp=np.dot(w,clipped)/sw
    vp=np.dot(w,(clipped-mp)**2)/sw;cov=np.dot(w,(y-my)*(clipped-mp))/sw;beta=vp/cov;bias=mp-beta*my
    active=(abs(teacher)<2).astype(np.float64);target=active/(active+.02)*(beta*y+bias-teacher);weight=w*(active+.02)
    gram=np.zeros((560,560));rhs=np.zeros(560);sumf=np.zeros(560);sumt=0.;total=weight.sum()
    for a in range(0,n,4096):
        b=min(a+4096,n);v=np.array(h[a:b],np.float64);f=np.column_stack((v,v[:,UPPER[0]]*v[:,UPPER[1]]));ww=weight[a:b]
        weighted=f*np.sqrt(ww[:,None]);gram+=weighted.T@weighted;rhs+=f.T@(ww*target[a:b]);sumf+=f.T@ww;sumt+=np.dot(ww,target[a:b])
        if a//4096%32==0:event('hidden_cross_fit_moments',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
    mean=sumf/total;mt=sumt/total;centered=gram/total-np.outer(mean,mean);cross=rhs/total-mean*mt;std=np.sqrt(np.maximum(np.diag(centered),.0025))
    normalized=centered/std[:,None]/std[None,:];rr=cross/std
    np.savez(RUN/'fit_statistics.npz',gram=normalized,rhs=rr,mean=mean,std=std,target_mean=mt,beta=beta,bias=bias,total=total)
    for ridge in RIDGES:
        coef=np.linalg.solve(1.1*normalized+ridge*np.eye(560),rr)/std;intercept=mt/1.1-np.dot(mean,coef)
        matrix=np.zeros((32,32));matrix[UPPER]=coef[32:];matrix=(matrix+matrix.T)*.5
        np.savez(RUN/f'ridge{ridge:g}.npz',quadratic=matrix.astype(np.float32),linear=coef[:32].astype(np.float32),bias=np.float32(intercept))
    report=dict(rows=n,features=560,hidden_units=32,anchor=.1,ridges=RIDGES,trained_neural_parameters=False,
        parent='Confirmed model26',selection_or_audit_labels=False,beta=beta,bias=bias,seconds=time.perf_counter()-start)
    (RUN/'training_complete.json').write_text(json.dumps(report,indent=2));event('hidden_cross_training_complete',**report)


if __name__=='__main__':main()
