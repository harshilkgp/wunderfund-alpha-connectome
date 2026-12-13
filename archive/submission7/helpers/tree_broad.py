"""Resumable broad raw-tree training with bounded-memory LightGBM batches."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import argparse,gc,json,time
import numpy as np
import pyarrow.parquet as pq
from submission7.helpers.tree_features import FEATURE_COUNT,extract
from submission7.helpers.tree_pilot import table_data,metric

RUN=ROOT/'runs/v7_tree'
FULL=RUN/'full'


def cache(args):
    folder=FULL/'train';folder.mkdir(exist_ok=True,parents=True)
    groups=np.random.default_rng(71019).permutation(10607)[:args.groups]
    pilot_groups=np.load(RUN/'train_groups.npy')
    pilot_x=np.load(RUN/'train_X.npy',mmap_mode='r')
    pilot_y=np.load(RUN/'train_y.npy',mmap_mode='r')
    pilot_rows=len(pilot_y)//len(pilot_groups)
    lookup={int(g):i for i,g in enumerate(pilot_groups)}
    pf=None;started=time.perf_counter()
    for i,g in enumerate(groups):
        path=folder/f'{g:05d}.npz'
        if path.exists():continue
        if int(g) in lookup and args.rows<=pilot_rows:
            source=lookup[int(g)]*pilot_rows+np.linspace(0,pilot_rows-1,args.rows).astype(int)
            x,y=pilot_x[source],pilot_y[source]
        else:
            if pf is None:
                # The pilot is the prefix of this same permutation, so no later
                # group needs these mappings; release their resident pages.
                pilot_x._mmap.close();pilot_y._mmap.close()
                pilot_x=None;pilot_y=None
                pf=pq.ParquetFile(ROOT/'datasets/train.parquet')
            raw,y,_=table_data(pf,g)
            rows=np.sort(np.random.default_rng(7201900+int(g)).choice(np.arange(99,len(y)),args.rows,replace=False))
            x,y=extract(raw,rows),y[rows]
        temp=path.with_suffix('.tmp.npz')
        np.savez(temp,x=x,y=y)
        os.replace(temp,path)
        if (i+1)%64==0:
            state=dict(groups=i+1,total=len(groups),rows_per_group=args.rows,
                       seconds=round(time.perf_counter()-started,1))
            (FULL/'cache_status.json').write_text(json.dumps(state,indent=2))
            print(json.dumps(state),flush=True)
    np.save(FULL/'train_groups.npy',groups)
    counts=[]
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as d:counts.append(len(d['y']))
    y=np.empty((sum(counts),2),np.float32)
    offset=0
    with open(FULL/'train_X.bin','wb') as dest:
        for g,n in zip(groups,counts):
            with np.load(folder/f'{g:05d}.npz') as d:
                dest.write(d['x'].tobytes(order='C'))
                y[offset:offset+n]=d['y']
            offset+=n
    np.save(FULL/'train_y.npy',y)
    (FULL/'data.json').write_text(json.dumps(dict(rows=len(y),features=FEATURE_COUNT,
                            groups=len(groups),rows_per_group=args.rows),indent=2))


def train(args):
    import lightgbm as lgb
    class DiskSequence(lgb.Sequence):
        batch_size=4096
        def __init__(self,path,rows):
            self.file=open(path,'rb');self.rows=rows
        def __len__(self):return self.rows
        def __getitem__(self,idx):
            if isinstance(idx,slice):
                start=idx.start or 0;stop=idx.stop or self.rows
                self.file.seek(start*FEATURE_COUNT*4)
                return np.frombuffer(self.file.read((stop-start)*FEATURE_COUNT*4),np.float32).reshape(-1,FEATURE_COUNT).copy()
            self.file.seek(int(idx)*FEATURE_COUNT*4)
            return np.frombuffer(self.file.read(FEATURE_COUNT*4),np.float32).astype(np.float64)
    y=np.load(FULL/'train_y.npy')
    records=[]
    for g in range(0,args.valid_groups,2):
        with np.load(RUN/'valid'/f'{g:05d}.npz') as d:records.append((d['x'][::4],d['y'][::4]))
    vx=np.concatenate([r[0] for r in records]);vy=np.concatenate([r[1] for r in records])
    del records;gc.collect()
    params=dict(objective='regression',metric='None',learning_rate=.035,num_leaves=63,
                max_depth=9,min_data_in_leaf=160,lambda_l2=30.,feature_fraction=.85,
                bagging_fraction=.85,bagging_freq=1,max_bin=63,bin_construct_sample_cnt=30000,
                num_threads=2,verbosity=-1,seed=71019,deterministic=True,force_col_wise=True)
    sequence=DiskSequence(FULL/'train_X.bin',len(y))
    ds=lgb.Dataset(sequence,label=np.ascontiguousarray(y[:,0]),weight=np.ascontiguousarray(np.abs(y[:,0])),params=params)
    ds.construct()
    vs=lgb.Dataset(vx,label=np.ascontiguousarray(vy[:,0]),weight=np.ascontiguousarray(np.abs(vy[:,0])),reference=ds,params=params)
    vs.construct()
    del vx;gc.collect()
    report=dict(data=json.loads((FULL/'data.json').read_text()),params=params,models=[])
    for k in range(2):
        ds.set_label(np.ascontiguousarray(y[:,k]));ds.set_weight(np.ascontiguousarray(np.abs(y[:,k])))
        vs.set_label(np.ascontiguousarray(vy[:,k]));vs.set_weight(np.ascontiguousarray(np.abs(vy[:,k])))
        start=time.perf_counter()
        model=lgb.train(params,ds,num_boost_round=args.rounds,valid_sets=[vs],feval=metric,
                        callbacks=[lgb.early_stopping(100),lgb.log_evaluation(50)])
        model.save_model(str(FULL/f't{k}.txt'))
        row=dict(target=k,iterations=model.best_iteration,selection_thinned=model.best_score,
                 seconds=round(time.perf_counter()-start,1))
        report['models'].append(row)
        (FULL/'training_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(row),flush=True)
        del model;gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cache','train'])
    p.add_argument('--groups',type=int,default=10607);p.add_argument('--rows',type=int,default=64)
    p.add_argument('--valid-groups',type=int,default=128);p.add_argument('--rounds',type=int,default=1600)
    args=p.parse_args();globals()[args.action](args)
