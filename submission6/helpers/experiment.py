"""Resumable low-memory tree experiment, with validation-only model selection."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse, json, time, gc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from submission6.helpers.features import RUN,FEATURE_COUNT,extract
from utils import weighted_pearson

def cache_one(group,split):
    folder=RUN/split
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{group:05d}.npz'
    if path.exists(): return int(group),False
    d=extract(group,split)
    if split=='train':
        ix=np.sort(np.random.default_rng(61000+int(group)).choice(np.arange(99,20000),64,replace=False))
    else:
        ix=np.union1d(np.flatnonzero(d['scored']),np.arange(99,20000,20))
    temp=path.with_suffix('.tmp.npz')
    np.savez(temp,**{k:v[ix] for k,v in d.items()},steps=ix)
    os.replace(temp,path)
    return int(group),True

def cache(args):
    threadpool_limits(1)
    groups=np.random.default_rng(6101).permutation(10607) if args.split=='train' else np.arange(1873)
    if args.even: groups=groups[groups%2==0]
    if args.limit: groups=groups[:args.limit]
    start=time.perf_counter(); count=0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(groups),args.workers):
            for g,new in pool.map(lambda g:cache_one(int(g),args.split),groups[pos:pos+args.workers]): count+=int(new)
            if (pos+args.workers)%16==0 or pos+args.workers>=len(groups):
                state=dict(split=args.split,complete=min(pos+args.workers,len(groups)),requested=len(groups),
                           new=count,seconds=round(time.perf_counter()-start,1))
                (RUN/f'cache_{args.split}_status.json').write_text(json.dumps(state,indent=2))
                print(json.dumps(state),flush=True)

def assemble(groups,split,name,only_scored=False):
    # Memmap keeps the raw training matrix out of the Python heap.
    counts=[]
    for group in groups:
        with np.load(RUN/split/f'{int(group):05d}.npz') as p:
            counts.append(int(p['scored'].sum()) if only_scored else len(p['y']))
    total=sum(counts)
    X=np.lib.format.open_memmap(RUN/f'{name}_X.npy',mode='w+',dtype=np.float32,shape=(total,FEATURE_COUNT))
    y=np.empty((total,2),np.float32); raw=np.empty_like(y); old=np.empty_like(y)
    pos=0
    for group,n in zip(groups,counts):
        with np.load(RUN/split/f'{int(group):05d}.npz') as p:
            ix=p['scored'] if only_scored else slice(None)
            X[pos:pos+n]=p['x'][ix]; y[pos:pos+n]=p['y'][ix]; raw[pos:pos+n]=p['raw'][ix]; old[pos:pos+n]=p['old'][ix]
        pos+=n
    X.flush()
    return X,y,raw,old

def train(args):
    import lightgbm as lgb
    threadpool_limits(1)
    groups=np.random.default_rng(6101).permutation(10607)
    if args.limit: groups=groups[:args.limit]
    valid=np.arange(0,1873,2)[:args.valid_groups]
    X,y,raw,old=assemble(groups,'train',args.name+'_train')
    # Keep the validation screen bounded; no audit groups train or select models.
    V,vy,vr,vo=assemble(valid,'valid',args.name+'_valid',True)
    (RUN/args.name).mkdir(exist_ok=True)
    metadata=dict(training_sequences=len(groups),training_sample_rows=len(y),rows_per_training_sequence=64,
                  context_rows=len(groups)*20000,selection_groups=valid.tolist(),features=FEATURE_COUNT,
                  all_training_sequences=len(groups)==10607,
                  method='Target-weighted boosted residual; frozen supplied GRU and submission4 base')
    (RUN/args.name/'training.json').write_text(json.dumps(metadata,indent=2))
    for k in range(2):
        params=dict(objective='regression',metric='l2',learning_rate=.04,num_leaves=31,max_depth=7,
                    min_data_in_leaf=200,lambda_l2=20.,feature_fraction=.85,bagging_fraction=.85,
                    bagging_freq=1,max_bin=63,num_threads=args.threads,verbosity=-1,seed=6108+k,
                    deterministic=True,force_col_wise=True)
        trainset=lgb.Dataset(X,label=y[:,k]-raw[:,k],weight=np.abs(y[:,k]),free_raw_data=True)
        valset=lgb.Dataset(V,label=vy[:,k]-vr[:,k],weight=np.abs(vy[:,k]),reference=trainset,free_raw_data=True)
        start=time.perf_counter()
        model=lgb.train(params,trainset,num_boost_round=args.rounds,valid_sets=[valset],
                        callbacks=[lgb.early_stopping(60),lgb.log_evaluation(25)])
        model.save_model(str(RUN/args.name/f't{k}.txt'))
        correction=model.predict(V,num_threads=args.threads)
        best=(-np.inf,None)
        for blend in (.25,.5,.75,1.):
            p=vr[:,k]+blend*correction
            for power in (.85,1.):
                for scale in (.75,1.,1.25,1.5):
                    score=weighted_pearson(vy[:,k],scale*np.sign(p)*np.abs(p)**power)
                    if score>best[0]: best=(score,dict(blend=blend,power=power,scale=scale))
        result=dict(target=k,iterations=model.best_iteration,seconds=time.perf_counter()-start,
                    baseline=weighted_pearson(vy[:,k],vo[:,k]),chosen_score=best[0],config=best[1])
        (RUN/args.name/f't{k}_selection.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        del model,trainset,valset;gc.collect()

def evaluate(args):
    import lightgbm as lgb
    threadpool_limits(1)
    models=[lgb.Booster(model_file=str(RUN/args.name/f't{k}.txt')) for k in range(2)]
    configs=[json.loads((RUN/args.name/f't{k}_selection.json').read_text())['config'] for k in range(2)]
    groups=np.arange(1873)
    if args.even: groups=groups[groups%2==0]
    if args.limit: groups=groups[:args.limit]
    records=[]
    for group in groups:
        path=RUN/'valid'/f'{int(group):05d}.npz'
        if not path.exists(): cache_one(int(group),'valid')
        with np.load(path) as d:
            x=d['x'];raw=d['raw']; p=np.empty_like(raw)
            for k in range(2):
                c=configs[k];z=raw[:,k]+c['blend']*models[k].predict(x,num_threads=args.threads)
                p[:,k]=c['scale']*np.sign(z)*np.abs(z)**c['power']
            records.append(dict(y=d['y'],old=d['old'],new=p,scored=d['scored'],
                                alternate=(d['steps']-99)%20==0,group=np.full(len(raw),group,np.int16)))
        if len(records)%32==0: print(json.dumps({'validated_sequences':len(records),'requested':len(groups)}),flush=True)
    data={key:np.concatenate([r[key] for r in records]) for key in records[0]}
    report=dict(validation_sequences=len(groups),pilot=bool(args.limit),candidates={})
    for split,mask in [('selection',data['scored']&(data['group']%2==0)),
                       ('audit',data['scored']&(data['group']%2==1)),('full',data['scored']),
                       ('alternate',data['alternate'])]:
        if not mask.any(): continue
        scores={name:[weighted_pearson(data['y'][mask,k],data[name][mask,k]) for k in range(2)] for name in ('old','new')}
        report['candidates'][split]=dict(scores,gain=float(np.mean(scores['new'])-np.mean(scores['old'])))
    np.savez(RUN/args.name/'evaluation_predictions.npz',**data)
    (RUN/args.name/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cache','train','evaluate']);p.add_argument('--split',default='train',choices=['train','valid'])
    p.add_argument('--limit',type=int,default=0);p.add_argument('--even',action='store_true');p.add_argument('--workers',type=int,default=1)
    p.add_argument('--name',default='pilot');p.add_argument('--valid-groups',type=int,default=64)
    p.add_argument('--rounds',type=int,default=400);p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();RUN.mkdir(exist_ok=True,parents=True)
    {'cache':cache,'train':train,'evaluate':evaluate}[a.action](a)
