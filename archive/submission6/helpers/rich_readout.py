"""Train a compact first-GRU/extra-timescale residual readout using train only."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from submission6.helpers.features import extract
from utils import weighted_pearson
RUN=ROOT/'runs/rich_v6'

def one(group):
    d=extract(int(group),'train',rich=True)
    # Every training sequence supplies causal context. Uniformly sample 128
    # target moments per sequence, independently of targets or masks.
    ix=np.sort(np.random.default_rng(71000+int(group)).choice(np.arange(99,20000),128,replace=False))
    f=d['rich'][ix]
    y=d['y'][ix];residual=y-d['raw'][ix]
    a=np.zeros((2,707,707),np.float64);b=np.zeros((2,707),np.float64)
    for k in range(2):
        w=np.abs(y[:,k]);fw=f*np.sqrt(w[:,None]);a[k]=fw.T@fw;b[k]=f.T@(w*residual[:,k])
    return int(group),a,b

def fit(args):
    threadpool_limits(1);RUN.mkdir(exist_ok=True)
    path=RUN/'statistics.npz'
    a=np.zeros((2,707,707),np.float64);b=np.zeros((2,707),np.float64);done=set()
    if path.exists():
        with np.load(path) as p:a=p['a'];b=p['b'];done=set(p['groups'].tolist())
    groups=np.random.default_rng(6101).permutation(10607)
    if args.limit:groups=groups[:args.limit]
    remaining=[g for g in groups if g not in done]
    start=time.perf_counter();before=len(done)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(remaining),args.workers):
            for group,aa,bb in pool.map(one,remaining[pos:pos+args.workers]):a+=aa;b+=bb;done.add(group)
            if (pos//args.workers)%4==0 or pos+args.workers>=len(remaining):
                np.savez(RUN/'statistics.tmp.npz',a=a,b=b,groups=np.array(sorted(done),np.int32))
                os.replace(RUN/'statistics.tmp.npz',path)
                report=dict(sequences=len(done),requested=len(groups),new=len(done)-before,seconds=round(time.perf_counter()-start,1))
                (RUN/'status.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    models={}
    for penalty in (.0001,.001,.01,.1,1.):
        columns=[]
        for k in range(2):
            scale=np.sqrt(np.maximum(np.diag(a[k]),1e-9));matrix=a[k]/scale[:,None]/scale[None,:]
            reg=np.eye(707)*penalty;reg[0,0]=0
            columns.append(np.linalg.solve(matrix+reg,b[k]/scale)/scale)
        models[f'ridge_{penalty}']=np.array(columns,np.float32).T
    np.savez(RUN/f'{args.name}_readouts.npz',**models)
    (RUN/f'{args.name}_training.json').write_text(json.dumps(dict(training_sequences=len(done),
        all_training_sequences=len(done)==10607,context_rows=20000*len(done),sampled_training_rows=128*len(done),
        method='Weighted ridge residual on first GRU state, its square, raw deltas and EMA deviations at spans 8/128/2048'),indent=2))

def evaluate(args):
    threadpool_limits(1);models=dict(np.load(RUN/f'{args.name}_readouts.npz'))
    groups=np.arange(0,1873,2) if args.even else np.arange(1873)
    if args.limit:groups=groups[:args.limit]
    def worker(group):
        d=extract(int(group),'valid',rich=True)
        idx=np.union1d(np.flatnonzero(d['scored']),np.arange(99,20000,20))
        result={k:d[k][idx] for k in ('y','old','raw','scored')}
        result['alternate']=(idx-99)%20==0
        result['group']=np.full(len(idx),group,np.int16)
        for key,coef in models.items():result[key]=d['rich'][idx]@coef
        return result
    records=[];start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(groups),args.workers):
            records.extend(pool.map(worker,groups[pos:pos+args.workers]))
            if (pos//args.workers)%8==0 or pos+args.workers>=len(groups):
                print(json.dumps(dict(validated=len(records),requested=len(groups),seconds=round(time.perf_counter()-start,1))),flush=True)
    data={key:np.concatenate([r[key] for r in records]) for key in records[0]}
    np.savez(RUN/f'{args.name}_validation.npz',**data)
    select(args.name,data,models)

def select(name,data,models):
    selection=data['scored']&(data['group']%2==0)
    chosen=[];p=np.zeros_like(data['raw']);calibration_baselines=[]
    for k in range(2):
        best=(-np.inf,None);baseline_best=-np.inf
        for source in models:
            for blend in (0.,.25,.5,.75,1.):
                raw=data['raw'][selection,k]+blend*data[source][selection,k]
                for power in (.85,1.):
                    for scale in (.75,1.,1.25,1.5):
                        prediction=scale*np.sign(raw)*np.abs(raw)**power
                        score=weighted_pearson(data['y'][selection,k],prediction)
                        if blend==0:baseline_best=max(baseline_best,score)
                        if score>best[0]:best=(score,dict(source=source,blend=blend,power=power,scale=scale))
        cfg=best[1];chosen.append(cfg);calibration_baselines.append(float(baseline_best))
        raw=data['raw'][:,k]+cfg['blend']*data[cfg['source']][:,k]
        p[:,k]=cfg['scale']*np.sign(raw)*np.abs(raw)**cfg['power']
    report=dict(targets=chosen,validation_sequences=len(np.unique(data['group'])),
                best_selection_calibration_without_new_features=calibration_baselines,scores={})
    for split,mask in [('selection',selection),('audit',data['scored']&(data['group']%2==1)),
                       ('full',data['scored']),('alternate',data['alternate'])]:
        if not mask.any():continue
        pair=[weighted_pearson(data['y'][mask,k],p[mask,k]) for k in range(2)]
        old=[weighted_pearson(data['y'][mask,k],data['old'][mask,k]) for k in range(2)]
        report['scores'][split]=dict(previous=old,new=pair,gain=float(np.mean(pair)-np.mean(old)))
    (RUN/f'{name}_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fit','evaluate']);parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--name',default='pilot');parser.add_argument('--even',action='store_true')
    args=parser.parse_args();{'fit':fit,'evaluate':evaluate}[args.action](args)
