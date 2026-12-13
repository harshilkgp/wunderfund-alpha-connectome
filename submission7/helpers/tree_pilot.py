"""Bounded-memory independent tree benchmark using only train labels."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import argparse, gc, json, time
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission7.helpers.tree_features import extract, FEATURE_COUNT
from utils import FEATURE_COLUMNS, weighted_pearson

RUN = ROOT/'runs/v7_tree'


def table_data(pf, group):
    table = pf.read_row_group(int(group), use_threads=False)
    x = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS])
    y = np.column_stack([table[c].to_numpy() for c in ('t0', 't1')])
    scored = table['is_scored'].to_numpy() if 'is_scored' in table.column_names else None
    return x, np.clip(y, -2, 2), scored


def cache(args):
    RUN.mkdir(exist_ok=True, parents=True)
    pf = pq.ParquetFile(ROOT/'datasets/train.parquet')
    groups = np.random.default_rng(71019).permutation(pf.num_row_groups)[:args.groups]
    np.save(RUN/'train_groups.npy', groups)
    X = np.lib.format.open_memmap(RUN/'train_X.npy', mode='w+', dtype=np.float32,
                                 shape=(len(groups)*args.rows, FEATURE_COUNT))
    Y = np.lib.format.open_memmap(RUN/'train_y.npy', mode='w+', dtype=np.float32,
                                 shape=(len(groups)*args.rows, 2))
    started = time.perf_counter()
    for i, g in enumerate(groups):
        x,y,_ = table_data(pf, g)
        rows = np.sort(np.random.default_rng(7101900+int(g)).choice(np.arange(99,len(y)), args.rows, replace=False))
        X[i*args.rows:(i+1)*args.rows] = extract(x, rows)
        Y[i*args.rows:(i+1)*args.rows] = y[rows]
        if (i+1)%64 == 0:
            X.flush(); Y.flush()
            print(json.dumps(dict(event='cache_train',groups=i+1,seconds=round(time.perf_counter()-started,1))),flush=True)
    del X, Y, pf
    gc.collect()
    pf = pq.ParquetFile(ROOT/'datasets/valid.parquet')
    folder=RUN/'valid';folder.mkdir(exist_ok=True)
    for g in range(args.valid_groups):
        x,y,scored=table_data(pf,g)
        rows=np.flatnonzero(scored)
        np.savez(folder/f'{g:05d}.npz',x=extract(x,rows),y=y[rows],steps=rows)
        if (g+1)%16==0:
            print(json.dumps(dict(event='cache_valid',groups=g+1,seconds=round(time.perf_counter()-started,1))),flush=True)


def metric(prediction, dataset):
    return 'global_wp', weighted_pearson(dataset.get_label(), prediction), True


def train(args):
    import lightgbm as lgb
    X=np.load(RUN/'train_X.npy',mmap_mode='r')
    y=np.load(RUN/'train_y.npy')
    records=[]
    for g in range(0,args.valid_groups,2):
        with np.load(RUN/'valid'/f'{g:05d}.npz') as d:
            # Small, uniformly thinned selection set bounds training memory.
            records.append((d['x'][::4],d['y'][::4]))
    vx=np.concatenate([r[0] for r in records]);vy=np.concatenate([r[1] for r in records])
    del records;gc.collect()
    params=dict(objective='regression', metric='None',learning_rate=.035,num_leaves=63,
                max_depth=9,min_data_in_leaf=120,lambda_l2=30.,feature_fraction=.85,
                bagging_fraction=.85,bagging_freq=1,max_bin=63,num_threads=2,
                verbosity=-1,seed=71019,deterministic=True,force_col_wise=True)
    report=dict(train_sequences=len(np.load(RUN/'train_groups.npy')),train_rows=len(y),
                feature_count=FEATURE_COUNT,selection_groups=list(range(0,args.valid_groups,2)),
                audit_groups=list(range(1,args.valid_groups,2)),models=[])
    for k in range(2):
        start=time.perf_counter()
        ds=lgb.Dataset(X,label=y[:,k],weight=np.abs(y[:,k]),free_raw_data=True)
        vs=lgb.Dataset(vx,label=vy[:,k],weight=np.abs(vy[:,k]),reference=ds,free_raw_data=True)
        model=lgb.train(params,ds,num_boost_round=args.rounds,valid_sets=[vs],feval=metric,
                        callbacks=[lgb.early_stopping(100),lgb.log_evaluation(50)])
        model.save_model(str(RUN/f't{k}.txt'))
        record=dict(target=k,iterations=model.best_iteration,selection_thinned=model.best_score,
                    seconds=round(time.perf_counter()-start,1))
        report['models'].append(record)
        (RUN/'training_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(record),flush=True)
        del ds,vs,model;gc.collect()


def evaluate(args):
    import lightgbm as lgb
    models=[lgb.Booster(model_file=str(RUN/f't{k}.txt')) for k in range(2)]
    old=np.load(ROOT/'runs/adapt_v6/final_validation.npz')
    oldgroups=old['group'];oldraw=old['raw'];oldy=old['y'];oldscored=old['scored']
    del old;gc.collect()
    records=[]
    for g in range(args.valid_groups):
        with np.load(RUN/'valid'/f'{g:05d}.npz') as d:
            x,y,steps=d['x'],d['y'],d['steps']
        path=ROOT/'runs/boosted_v6/valid'/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as p:
                idx=np.searchsorted(p['steps'],steps)
                raw=p['raw'][idx]
                assert np.allclose(y,p['y'][idx],atol=1e-6)
        else:
            idx=(oldgroups==g)&oldscored
            raw=oldraw[idx]
            assert np.allclose(y,oldy[idx],atol=1e-6)
        p=np.column_stack([m.predict(x,num_threads=2) for m in models]).astype(np.float32)
        records.append(dict(y=y,tree=p,raw=raw,group=np.full(len(y),g,np.int16),steps=steps))
    del oldgroups,oldraw,oldy,oldscored;gc.collect()
    data={key:np.concatenate([r[key] for r in records]) for key in records[0]}
    data['old4']=data['raw'].copy()
    data['old4'][:,0]*=1.5
    data['old4'][:,1]=np.sign(data['raw'][:,1])*np.abs(data['raw'][:,1])**.85
    np.savez(RUN/'evaluation_predictions.npz',**data)
    sel=data['group']%2==0
    report={'config':[],'selection':{},'audit':{}}
    mixture=np.empty_like(data['raw'])
    for k in range(2):
        best=(-1,None)
        for blend in (0.,.025,.05,.1,.15,.2,.3,.4,.5,1.):
            z=(1-blend)*data['raw'][:,k]+blend*data['tree'][:,k]
            power=1. if k==0 else .85
            scale=1.5 if k==0 else 1.
            score=weighted_pearson(data['y'][sel,k],scale*np.sign(z[sel])*np.abs(z[sel])**power)
            if score>best[0]:best=score,dict(blend=blend,scale=scale,power=power)
        cfg=best[1];report['config'].append(cfg)
        z=(1-cfg['blend'])*data['raw'][:,k]+cfg['blend']*data['tree'][:,k]
        mixture[:,k]=cfg['scale']*np.sign(z)*np.abs(z)**cfg['power']
    for name,mask in [('selection',sel),('audit',~sel)]:
        for source in ('raw','old4','tree'):
            report[name][source]=[weighted_pearson(data['y'][mask,k],data[source][mask,k]) for k in range(2)]
        report[name]['mixture']=[weighted_pearson(data['y'][mask,k],mixture[mask,k]) for k in range(2)]
    (RUN/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cache','train','evaluate'])
    p.add_argument('--groups',type=int,default=1024);p.add_argument('--rows',type=int,default=256)
    p.add_argument('--valid-groups',type=int,default=128);p.add_argument('--rounds',type=int,default=1200)
    a=p.parse_args();threadpool_limits(2);globals()[a.action](a)
