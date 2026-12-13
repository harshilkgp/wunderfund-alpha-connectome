"""Fit a supplied-label adaptation with sequence-disjoint train/select/audit.

Training: original train pilot plus valid groups divisible by four.
Selection: valid groups congruent to two modulo four. Audit: odd groups.
The visible mask can weight training examples, but is never an input feature.
"""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from submission6.helpers.features import extract
from utils import weighted_pearson
RUN=ROOT/'runs/adapt_v6'

def statistics(group):
    d=extract(int(group),'valid',rich=True)
    ix=np.flatnonzero(d['scored'])
    f=d['rich'][ix];y=d['y'][ix];residual=y-d['raw'][ix]
    a=np.empty((2,707,707),np.float64);b=np.empty((2,707),np.float64)
    for k in range(2):
        w=np.abs(y[:,k]);fw=f*np.sqrt(w[:,None]);a[k]=fw.T@fw;b[k]=f.T@(w*residual[:,k])
    return int(group),len(ix),a,b

def fit(args):
    threadpool_limits(1);RUN.mkdir(exist_ok=True)
    path=RUN/'statistics.npz';a=np.zeros((2,707,707));b=np.zeros((2,707));done=set();rows=0
    if path.exists():
        with np.load(path) as p:a=p['a'];b=p['b'];done=set(p['groups'].tolist());rows=int(p['rows'])
    groups=np.arange(0,1873,4)
    if args.limit:groups=groups[:args.limit]
    remaining=[g for g in groups if g not in done];start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(remaining),args.workers):
            for group,n,aa,bb in pool.map(statistics,remaining[pos:pos+args.workers]):a+=aa;b+=bb;done.add(group);rows+=n
            if (pos//args.workers)%4==0 or pos+args.workers>=len(remaining):
                np.savez(RUN/'statistics.tmp.npz',a=a,b=b,groups=np.array(sorted(done)),rows=rows)
                os.replace(RUN/'statistics.tmp.npz',path)
                report=dict(sequences=len(done),requested=len(groups),rows=rows,seconds=round(time.perf_counter()-start,1))
                (RUN/'status.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    with np.load(ROOT/'runs/rich_v6/statistics.npz') as p:ta=p['a'];tb=p['b'];train_groups=p['groups']
    models={}
    # Normalize by total target weight before mixing two supplied distributions.
    for fraction in (.25,.5,1.):
        aa=fraction*a/a[:,0,0,None,None]+(1-fraction)*ta/ta[:,0,0,None,None]
        bb=fraction*b/a[:,0,0,None]+(1-fraction)*tb/ta[:,0,0,None]
        for penalty in (.01,.1,1.):
            columns=[]
            for k in range(2):
                scale=np.sqrt(np.maximum(np.diag(aa[k]),1e-12));matrix=aa[k]/scale[:,None]/scale[None,:]
                reg=np.eye(707)*penalty;reg[0,0]=0
                columns.append(np.linalg.solve(matrix+reg,bb[k]/scale)/scale)
            models[f'fraction_{fraction}_ridge_{penalty}']=np.array(columns,np.float32).T
    np.savez(RUN/f'{args.name}_readouts.npz',**models)
    metadata=dict(training_valid_groups=sorted(int(g) for g in done),training_valid_sequences=len(done),
                  training_valid_scored_rows=rows,original_train_sequences=len(train_groups),original_train_rows=128*len(train_groups),
                  selection_rule='valid group % 4 == 2',audit_rule='valid group % 2 == 1',
                  feature_count=707,mask_is_input=False,sequence_id_is_input=False)
    (RUN/f'{args.name}_training.json').write_text(json.dumps(metadata,indent=2))

def evaluate(args):
    threadpool_limits(1);models=dict(np.load(RUN/f'{args.name}_readouts.npz'))
    groups=np.arange(2,1873,4) if args.selection_only else np.array([g for g in range(1873) if g%4!=0])
    if args.limit:groups=groups[:args.limit]
    training=json.loads((RUN/f'{args.name}_training.json').read_text())
    assert not set(groups.tolist()).intersection(training['training_valid_groups'])
    def worker(group):
        d=extract(int(group),'valid',rich=True)
        idx=np.union1d(np.flatnonzero(d['scored']),np.arange(99,20000,20))
        result={k:d[k][idx] for k in ('y','old','raw','scored')}
        result['alternate']=(idx-99)%20==0;result['group']=np.full(len(idx),group,np.int16)
        for key,coef in models.items():result[key]=d['rich'][idx]@coef
        return result
    records=[];start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(groups),args.workers):
            records.extend(pool.map(worker,groups[pos:pos+args.workers]))
            if (pos//args.workers)%8==0 or pos+args.workers>=len(groups):
                print(json.dumps(dict(validated=len(records),requested=len(groups),seconds=round(time.perf_counter()-start,1))),flush=True)
    data={key:np.concatenate([r[key] for r in records]) for key in records[0]}
    del records
    np.savez(RUN/f'{args.name}_validation.npz',**data)
    select(args.name,data,models)

def select(name,data,models):
    selection=data['scored']&(data['group']%4==2)
    chosen=[];p=np.zeros_like(data['raw'])
    for k in range(2):
        best=(-np.inf,None)
        for source in models:
            for blend in (0.,.25,.5,.75,1.):
                raw=data['raw'][selection,k]+blend*data[source][selection,k]
                for power in (.85,1.):
                    for scale in (.75,1.,1.25,1.5):
                        prediction=scale*np.sign(raw)*np.abs(raw)**power
                        score=weighted_pearson(data['y'][selection,k],prediction)
                        if score>best[0]:best=(score,dict(source=source,blend=blend,power=power,scale=scale))
        cfg=best[1];chosen.append(cfg)
        raw=data['raw'][:,k]+cfg['blend']*data[cfg['source']][:,k]
        p[:,k]=cfg['scale']*np.sign(raw)*np.abs(raw)**cfg['power']
    report=dict(targets=chosen,validation_sequences=len(np.unique(data['group'])),training_groups_excluded=True,scores={})
    for split,mask in [('selection',selection),('audit',data['scored']&(data['group']%2==1)),
                       ('heldout_combined',data['scored']),('alternate',data['alternate']),
                       ('audit_alternate',data['alternate']&(data['group']%2==1))]:
        if not mask.any():continue
        pair=[weighted_pearson(data['y'][mask,k],p[mask,k]) for k in range(2)]
        old=[weighted_pearson(data['y'][mask,k],data['old'][mask,k]) for k in range(2)]
        report['scores'][split]=dict(rows=int(mask.sum()),previous=old,new=pair,
                                    previous_mean=float(np.mean(old)),new_mean=float(np.mean(pair)),
                                    gain=float(np.mean(pair)-np.mean(old)))
    (RUN/f'{name}_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','evaluate']);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--name',default='pilot');p.add_argument('--selection-only',action='store_true')
    a=p.parse_args();{'fit':fit,'evaluate':evaluate}[a.action](a)
