"""Train-only residual ridge, importance weighted toward causal mask regimes.

Only actual every-20th moments from valid groups%4==0 fit the mask classifier.
Mask predictions reweight train labels; neither mask nor classifier is used
by the residual at inference. Target selection uses valid groups%4==2.
"""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,gc,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from submission7.helpers.kernel_experiment import transform
from utils import weighted_pearson
RUN=ROOT/'runs/v7_importance';CACHE=ROOT/'runs/boosted_v6'

def mask_fit():
    import lightgbm as lgb
    path=RUN/'mask_model.txt'
    if path.exists():return lgb.Booster(model_file=str(path))
    groups=[p for p in sorted((CACHE/'valid').glob('*.npz')) if int(p.stem)%4==0]
    counts=[]
    for p in groups:
        with np.load(p) as d:counts.append(int(np.sum((d['steps']-99)%20==0)))
    n=sum(counts);x=np.lib.format.open_memmap(RUN/'mask_x.npy',mode='w+',shape=(n,372),dtype=np.float32);y=np.empty(n,np.float32);pos=0
    for p,count in zip(groups,counts):
        with np.load(p) as d:
            ix=(d['steps']-99)%20==0;x[pos:pos+count]=d['x'][ix];y[pos:pos+count]=d['scored'][ix];pos+=count
    x.flush()
    dataset=lgb.Dataset(x,label=y,free_raw_data=True)
    params=dict(objective='binary',metric='binary_logloss',learning_rate=.05,num_leaves=7,max_depth=3,min_data_in_leaf=200,lambda_l2=30.,max_bin=63,num_threads=1,verbosity=-1,seed=7117,deterministic=True,force_col_wise=True)
    model=lgb.train(params,dataset,num_boost_round=150);model.save_model(str(path))
    (RUN/'mask_training.json').write_text(json.dumps({'groups':[int(p.stem) for p in groups],'rows':n,'positive_fraction':float(y.mean()),'sampling':'actual every20th required row, independent of is_scored','features':372,'trees':150,'max_depth':3,'mask_is_runtime_input':False},indent=2))
    del dataset,x,y;gc.collect();return model

def fit():
    threadpool_limits(1);RUN.mkdir(exist_ok=True,parents=True);classifier=mask_fit()
    with np.load(ROOT/'runs/v7_kernel/models.npz') as p:mu=p['mu'];sd=p['sd'];pc=p['pc']
    paths=sorted((CACHE/'train').glob('*.npz'));dim=transform(np.zeros((1,372),np.float32),mu,sd,pc).shape[1]
    stat_path=RUN/'statistics.npz';done=set();a=np.zeros((2,2,dim,dim),np.float64);b=np.zeros((2,2,dim),np.float64);p_total=0.;rows=0
    if stat_path.exists():
        with np.load(stat_path) as d:a=d['a'];b=d['b'];p_total=float(d['p_total']);rows=int(d['rows']);done=set(d['groups'].tolist())
    remaining=[p for p in paths if int(p.stem) not in done];start=time.perf_counter()
    for pos in range(0,len(remaining),16):
        chunk=remaining[pos:pos+16];xx=[];yy=[];rr=[]
        for path in chunk:
            with np.load(path) as d:xx.append(d['x']);yy.append(d['y']);rr.append(d['raw'])
        x=np.concatenate(xx);y=np.concatenate(yy);raw=np.concatenate(rr);del xx,yy,rr
        probability=classifier.predict(x,num_threads=1).astype(np.float32);p_total+=float(probability.sum(dtype=np.float64));rows+=len(x)
        f=transform(x,mu,sd,pc)
        for k in range(2):
            residual=y[:,k]-raw[:,k]
            for j,weight in enumerate((np.abs(y[:,k]),np.abs(y[:,k])*probability)):
                fw=f*np.sqrt(weight[:,None]);a[j,k]+=fw.T@fw;b[j,k]+=f.T@(weight*residual)
        done.update(int(p.stem) for p in chunk)
        if pos%128==0 or pos+16>=len(remaining):
            np.savez(RUN/'statistics.tmp.npz',a=a,b=b,p_total=p_total,rows=rows,groups=np.array(sorted(done)));os.replace(RUN/'statistics.tmp.npz',stat_path)
            print(json.dumps({'event':'fit','groups':len(done),'rows':rows,'seconds':round(time.perf_counter()-start,1)}),flush=True)
    probability_mean=p_total/rows;models={}
    del classifier;gc.collect()
    for floor in (.25,.5,1.):
        aa=floor*a[0]+((1-floor)/probability_mean)*a[1];bb=floor*b[0]+((1-floor)/probability_mean)*b[1]
        for penalty in (.001,.01,.1,1.,10.):
            coef=[]
            for k in range(2):
                scale=np.sqrt(np.maximum(np.diag(aa[k]),1e-9));matrix=aa[k]/scale[:,None]/scale[None,:];matrix.flat[::dim+1]+=penalty;matrix[0,0]-=penalty
                coef.append(np.linalg.solve(matrix,bb[k]/scale)/scale)
            models[f'floor_{floor}_ridge_{penalty}']=np.array(coef,np.float32).T
    np.savez(RUN/'models.npz',mu=mu,sd=sd,pc=pc,**models)
    (RUN/'training.json').write_text(json.dumps({'training_sequences':len(done),'training_rows':rows,'features':dim,'mean_mask_probability_train':probability_mean,'target_labels':'original train cache only','importance_formula':'floor + (1-floor)*predicted_mask_probability/mean_probability','normalization':'global target weights, no sequence/batch renormalization'},indent=2))

def evaluate():
    threadpool_limits(1)
    with np.load(RUN/'models.npz') as d:mu=d['mu'];sd=d['sd'];pc=d['pc'];models={k:d[k] for k in d.files if k not in ('mu','sd','pc')}
    records=[]
    for path in sorted((CACHE/'valid').glob('*.npz')):
        g=int(path.stem)
        if g%4!=2:continue
        with np.load(path) as d:
            r={key:d[key] for key in ('y','raw','old','scored')};r['alternate']=(d['steps']-99)%20==0;r['group']=np.full(len(r['y']),g,np.int16)
            # Bound transformed features to ~4MB regardless of group length.
            for key in models:r[key]=np.empty_like(r['raw'])
            for start in range(0,len(r['raw']),1024):
                stop=start+1024;f=transform(d['x'][start:stop],mu,sd,pc)
                for key,coef in models.items():r[key][start:stop]=f@coef
            records.append(r)
    data={key:np.concatenate([r[key] for r in records]) for key in records[0]};del records
    np.savez(RUN/'selection_predictions.npz',**data)
    chosen=[];prediction=np.zeros_like(data['raw']);selection=data['scored']
    for k in range(2):
        best=(-np.inf,None)
        for source in models:
            for blend in (0.,.1,.25,.5,1.):
                raw=data['raw'][selection,k]+blend*data[source][selection,k];p=(1.5 if k==0 else 1.)*np.sign(raw)*abs(raw)**(1. if k==0 else .85)
                score=weighted_pearson(data['y'][selection,k],p)
                if score>best[0]:best=(score,{'source':source,'blend':blend})
        cfg=best[1];chosen.append(cfg);raw=data['raw'][:,k]+cfg['blend']*data[cfg['source']][:,k]
        prediction[:,k]=(1.5 if k==0 else 1.)*np.sign(raw)*abs(raw)**(1. if k==0 else .85)
    report={'selection_sequences':len(np.unique(data['group'])),'selection_rule':'group % 4 == 2','training_rule':'target labels train cache only; mask classifier valid group % 4 == 0 every20 rows','chosen':chosen,'scores':{}}
    for name,mask in [('official',data['scored']),('every20',data['alternate'])]:
        scores={key:[weighted_pearson(data['y'][mask,k],value[mask,k]) for k in range(2)] for key,value in [('baseline4',data['old']),('new',prediction)]};scores['gain']=float(np.mean(scores['new'])-np.mean(scores['baseline4']));report['scores'][name]=scores
    # Report the ordinary unweighted fit as a separate controlled comparator.
    for floor in (.25,.5,1.):
        entries=[]
        for k in range(2):
            best=(-np.inf,None)
            for source in models:
                if not source.startswith(f'floor_{floor}_'):continue
                for blend in (0.,.1,.25,.5,1.):
                    raw=data['raw'][selection,k]+blend*data[source][selection,k];p=(1.5 if k==0 else 1.)*np.sign(raw)*abs(raw)**(1. if k==0 else .85)
                    score=weighted_pearson(data['y'][selection,k],p)
                    if score>best[0]:best=(score,{'source':source,'blend':blend})
            entries.append({'score':best[0],**best[1]})
        report[f'floor_{floor}']={'targets':entries,'mean_gain':float(np.mean([v['score'] for v in entries])-np.mean(report['scores']['official']['baseline4']))}
    (RUN/'selection_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','evaluate']);args=p.parse_args();RUN.mkdir(exist_ok=True,parents=True);globals()[args.action]()
