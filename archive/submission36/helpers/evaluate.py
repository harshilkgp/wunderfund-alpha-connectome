"""Test the already trained target0 output, keeping the model35 target1 fixed."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission35.helpers.core import *
from submission35.helpers.bundle import selected
from submission31.helpers.core import Forecast as Baseline
from submission30.helpers.evaluate import stream,result
from threadpoolctl import threadpool_limits
import psutil
PARENT=RUN;RUN=ROOT/'runs/v36_target0_reuse';RUN.mkdir(exist_ok=True)
OPTIONS=[(old,new) for old in (0.,.5,.75,1.) for new in (0.,.0625,.125,.25,.5)]


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra);p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


def forecasts(d,net,baseline,config,old,new):
    ref,_=baseline.features(d)
    with torch.no_grad():raw=net(torch.from_numpy(d['q'].astype(np.float32)/128)).numpy()
    parent=ref.copy();parent[:,1]=d['base'][:,1]+np.float32(config['blend'])*raw[:,1]
    pred=parent.copy();pred[:,0]=d['base'][:,0]+np.float32(old)*(ref[:,0]-d['base'][:,0])+np.float32(new)*raw[:,0]
    return pred,parent,ref,raw


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    config=json.loads((PARENT/'frozen_selection.json').read_text());net=selected(config);baseline=Baseline();folder=RUN/'selection_cache';folder.mkdir(exist_ok=True);start=time.perf_counter()
    for i,(g,d) in enumerate(stream([g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()])):
        _,parent,ref,raw=forecasts(d,net,baseline,config,1.,0.);total=np.zeros((len(OPTIONS),2,2,6));refs=np.zeros((2,2,2,6))
        for di,key in enumerate(('scored','alternate')):
            for ri,pr in enumerate((parent,ref)):refs[di,ri]=moments(d['y'][d[key]],pr[d[key]])
        for oi,(old,new) in enumerate(OPTIONS):
            pred=parent.copy();pred[:,0]=d['base'][:,0]+np.float32(old)*(ref[:,0]-d['base'][:,0])+np.float32(new)*raw[:,0]
            for di,key in enumerate(('scored','alternate')):total[oi,di]=moments(d['y'][d[key]],pred[d[key]])
        np.savez(folder/f'{g:05d}.npz',moments=total,reference=refs)
        if (i+1)%128==0:event('target0_reuse_selection',groups=i+1,seconds=round(time.perf_counter()-start,1))
    total=np.zeros((len(OPTIONS),2,2,6));reference=np.zeros((2,2,2,6))
    for g in range(2,1873,4):
        with np.load(folder/f'{g:05d}.npz') as z:total+=z['moments'];reference+=z['reference']
    s=score(total);r=score(reference);best=int(np.argmax(s[:,0].mean(1)));old,new=OPTIONS[best]
    choice=dict(old_weight=old,neural_blend=new,parent=config,official=result(s[best,0]),parent35=result(r[0,0]),public26=result(r[0,1]),
        selection_gain_vs_parent35=float(s[best,0].mean()-r[0,0].mean()),target1_unchanged=True,no_added_runtime_operations=True,
        audit_rule='Require positive additional mean gain and paired95% interval versus35, and positive combined gain versus26',public_score=None)
    path=RUN/'frozen_selection.json'
    if path.exists():assert json.loads(path.read_text())==choice
    path.write_text(json.dumps(choice,indent=2));event('target0_reuse_selection_frozen',**{k:v for k,v in choice.items() if k!='parent'})
    if choice['selection_gain_vs_parent35']<=1e-5:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No meaningful additional selection gain',selection=choice,audit_run=False),indent=2));return
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True);start=time.perf_counter()
    for i,(g,d) in enumerate(stream([g for g in range(1,1873,2) if not (folder/f'{g:05d}.npz').exists()])):
        pred,parent,ref,raw=forecasts(d,net,baseline,config,old,new)
        v=np.array([[moments(d['y'][d[key]],pp[d[key]]) for pp in (pred,parent,ref)] for key in ('scored','alternate')]);np.savez(folder/f'{g:05d}.npz',moments=v)
        if (i+1)%128==0:event('target0_reuse_audit',groups=i+1,seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in range(1,1873,2):
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    values=np.asarray(values);s=score(values.sum(0));rng=np.random.default_rng(310650);draws=[]
    for _ in range(2000):
        ss=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(np.stack((ss[:,0].mean(1)-ss[:,1].mean(1),ss[:,0].mean(1)-ss[:,2].mean(1))))
    ci=np.quantile(draws,[.025,.975],axis=0);gains=np.stack((s[:,0].mean(1)-s[:,1].mean(1),s[:,0].mean(1)-s[:,2].mean(1)))
    report=dict(official=result(s[0,0]),parent35=result(s[0,1]),public26=result(s[0,2]),gain_vs_parent35=gains[0].tolist(),gain_vs_public26=gains[1].tolist(),
        paired_intervals95=ci.tolist(),quality_gate_passed=bool(gains[0,0]>0 and ci[0,0,0]>0 and gains[1,0]>0 and ci[0,1,0]>0),public_score=None)
    np.savez(RUN/'audit_moments.npz',validation=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('target0_reuse_audit_complete',**report)


if __name__=='__main__':main()
