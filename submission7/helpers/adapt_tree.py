"""Nonlinear adaptation using supplied labels and sequence-disjoint evaluation.

Fit valid groups%4==0; select groups%4==2; audit odd groups. No mask/id input.
"""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,gc,time
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission7.helpers.tree_features import extract,FEATURE_COUNT
from utils import FEATURE_COLUMNS,weighted_pearson
RUN=ROOT/'runs/v7_adapt_tree'

def baselines():
    with np.load(ROOT/'runs/refinement_v3/validation_predictions.npz') as d:
        groups=d['group'];y=d['y'];ref=d['reference'];head=d['head'];lin=d['linear_ridge_0.1']
    raw=ref.copy();raw[:,0]=lin[:,0]+.5*(head[:,0]-ref[:,0]);raw[:,1]=head[:,1]
    starts=np.searchsorted(groups,np.arange(1874))
    return raw,y,starts

def cache(args):
    RUN.mkdir(exist_ok=True,parents=True);folder=RUN/'cache';folder.mkdir(exist_ok=True)
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet');raw,targets,starts=baselines();start=time.perf_counter()
    for g in range(args.groups):
        path=folder/f'{g:05d}.npz'
        if path.exists():continue
        table=pf.read_row_group(g,use_threads=False)
        x=np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]);y=np.column_stack([table[c].to_numpy() for c in ('t0','t1')])
        rows=np.flatnonzero(table['is_scored'].to_numpy())
        b=raw[starts[g]:starts[g+1]];yy=np.clip(y[rows],-2,2)
        np.testing.assert_array_equal(yy,targets[starts[g]:starts[g+1]])
        f=extract(x,rows)
        np.savez(path,x=np.column_stack([f,b]),y=yy,raw=b,steps=rows)
        if (g+1)%32==0:print(json.dumps(dict(cached=g+1,seconds=time.perf_counter()-start)),flush=True)

def assemble(groups,tag,stride=1):
    n=sum(len(np.load(RUN/'cache'/f'{g:05d}.npz')['y'][::stride]) for g in groups)
    x=np.lib.format.open_memmap(RUN/f'{tag}_x.npy',mode='w+',dtype=np.float32,shape=(n,FEATURE_COUNT+2))
    y=np.empty((n,2),np.float32);raw=np.empty_like(y);ids=np.empty(n,np.int16);pos=0
    for g in groups:
        with np.load(RUN/'cache'/f'{g:05d}.npz') as d:
            end=pos+len(d['y'][::stride]);x[pos:end]=d['x'][::stride];y[pos:end]=d['y'][::stride];raw[pos:end]=d['raw'][::stride];ids[pos:end]=g;pos=end
    x.flush();return x,y,raw,ids

def calibrated(raw,k):return (1.5 if k==0 else 1)*np.sign(raw)*abs(raw)**(1 if k==0 else .85)

def train(args):
    import lightgbm as lgb
    threadpool_limits(2)
    x,y,raw,ids=assemble(list(range(0,args.groups,4)),args.name+'_train',args.train_stride)
    v,vy,vr,vg=assemble(list(range(2,args.groups,4)),args.name+'_select',args.selection_stride)
    report=dict(training_sequences=len(np.unique(ids)),training_rows=len(y),selection_sequences=len(np.unique(vg)),train_stride=args.train_stride,selection_stride=args.selection_stride,checkpoint_metric='global_wp' if args.metric_wp else 'weighted_mse',targets=[])
    for k in range(2):
        params=dict(objective='regression',metric='l2',learning_rate=.03,num_leaves=31,max_depth=7,
            min_data_in_leaf=400,lambda_l2=100.,feature_fraction=.85,bagging_fraction=.8,bagging_freq=1,
            max_bin=63,num_threads=2,verbosity=-1,seed=71021,deterministic=True,force_col_wise=True)
        ds=lgb.Dataset(x,label=y[:,k]-raw[:,k],weight=np.abs(y[:,k]),free_raw_data=True)
        vs=lgb.Dataset(v,label=vy[:,k]-vr[:,k],weight=np.abs(vy[:,k]),reference=ds,free_raw_data=True)
        evaluator=None
        if args.metric_wp:
            params['metric']='None'
            def evaluator(prediction,dataset):
                scores=[weighted_pearson(vy[:,k],calibrated(vr[:,k]+blend*prediction,k)) for blend in (.25,.5,1.)]
                return 'global_wp',max(scores),True
        model=lgb.train(params,ds,num_boost_round=args.rounds,valid_sets=[vs],feval=evaluator,callbacks=[lgb.early_stopping(100),lgb.log_evaluation(50)])
        model.save_model(str(RUN/f'{args.name}_t{k}.txt'));p=model.predict(v,num_threads=2)
        best=(-1,None)
        for blend in (0.,.1,.25,.5,.75,1.):
            score=weighted_pearson(vy[:,k],calibrated(vr[:,k]+blend*p,k))
            if score>best[0]:best=(score,blend)
        old=weighted_pearson(vy[:,k],calibrated(vr[:,k],k))
        entry=dict(target=k,trees=model.best_iteration,blend=best[1],selection=best[0],baseline=old,gain=best[0]-old)
        report['targets'].append(entry);print(json.dumps(entry),flush=True)
        del model,ds,vs;gc.collect()
    (RUN/f'{args.name}_selection.json').write_text(json.dumps(report,indent=2))

def evaluate(args):
    import lightgbm as lgb
    cfg=json.loads((RUN/f'{args.name}_selection.json').read_text())
    models=[lgb.Booster(model_file=str(RUN/f'{args.name}_t{k}.txt')) for k in range(2)]
    rec=[]
    for g in range(args.groups):
        if g%4==0:continue
        with np.load(RUN/'cache'/f'{g:05d}.npz') as d:
            raw=d['raw'];new=raw.copy();old=raw.copy()
            for k in range(2):
                new[:,k]=calibrated(raw[:,k]+cfg['targets'][k]['blend']*models[k].predict(d['x'],num_threads=2),k)
                old[:,k]=calibrated(raw[:,k],k)
            rec.append(dict(y=d['y'],old=old,new=new,group=np.full(len(raw),g,np.int16)))
    d={k:np.concatenate([r[k] for r in rec]) for k in rec[0]};report={}
    for name,mask in [('selection',d['group']%4==2),('audit',d['group']%2==1),('heldout',d['group']%4!=0)]:
        pair={m:[weighted_pearson(d['y'][mask,k],d[m][mask,k]) for k in range(2)] for m in ('old','new')}
        report[name]=dict(pair,gain=float(np.mean(pair['new'])-np.mean(pair['old'])),sequences=len(np.unique(d['group'][mask])))
    np.savez(RUN/f'{args.name}_predictions.npz',**d)
    (RUN/f'{args.name}_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cache','train','evaluate']);p.add_argument('--groups',type=int,default=512)
    p.add_argument('--name',default='pilot');p.add_argument('--rounds',type=int,default=600)
    p.add_argument('--train-stride',type=int,default=2);p.add_argument('--selection-stride',type=int,default=4)
    p.add_argument('--metric-wp',action='store_true')
    a=p.parse_args();globals()[a.action](a)
