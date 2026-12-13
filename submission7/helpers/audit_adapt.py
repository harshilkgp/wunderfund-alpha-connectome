"""Full, sequence-disjoint audit of the validation-trained residual trees.

All backbone predictions come from the existing causal validation cache. New
features are recomputed from full input sequences; targets only check alignment
and score outputs. Hyperparameters are frozen on group % 4 == 2 before any odd
sequence metrics are computed.
"""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse,gc,hashlib,json,time
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission7.helpers.tree_features import extract,FEATURE_COUNT
from utils import FEATURE_COLUMNS

RUN=ROOT/'runs/v7_adapt_audit'
MODEL=ROOT/'runs/v7_adapt_tree'
BASE=ROOT/'runs/adapt_v6/final_validation.npz'
DOMAINS=('official','alternate')
MODELS=('submission4','submission6','fixed_tree','selected_tree')

def calibrated(raw,k):
    return (1.5 if k==0 else 1)*np.sign(raw)*np.abs(raw)**(1 if k==0 else .85)

def moments(y,p):
    y=np.clip(np.asarray(y,np.float32),-2,2).astype(np.float64)
    p=np.clip(np.asarray(p,np.float32),-2,2).astype(np.float64)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Nonfinite target or prediction')
    w=np.abs(y)
    return np.stack((w.sum(axis=0),(w*y).sum(axis=0),(w*y*y).sum(axis=0),
                     (w*p).sum(axis=0),(w*p*p).sum(axis=0),(w*y*p).sum(axis=0)),axis=-1)

def score(m):
    result=[]
    for row in m:
        w,wy,wyy,wp,wpp,wyp=row
        if w<1e-8:result.append(0.);continue
        vy=max(0.,wyy/w-(wy/w)**2)
        vp=max(0.,wpp/w-(wp/w)**2)
        result.append(float(np.clip((wyp/w-wy*wp/w**2)/np.sqrt(vy*vp),-1,1))
                      if np.sqrt(vy)>1e-8 and np.sqrt(vp)>1e-8 else 0.)
    return result

def bootstrap(sequence_moments,groups,name,repeats=2000):
    """Paired resampling of complete odd audit sequences after choices freeze."""
    values=sequence_moments[np.asarray(groups)%2==1]
    rng=np.random.default_rng(7202001)
    gains=np.empty((repeats,len(DOMAINS),2,2,2),np.float64)
    # Dimensions: repeat, domain, candidate(fixed/selected), reference(4/6), target.
    for i in range(repeats):
        total=values[rng.integers(0,len(values),len(values))].sum(axis=0)
        for domain in range(len(DOMAINS)):
            pair=np.array([score(m) for m in total[domain]])
            for candidate in range(2):
                for reference in range(2):
                    gains[i,domain,candidate,reference]=pair[candidate+2]-pair[reference]
    point=values.sum(axis=0)
    report=dict(audit_sequences=len(values),replicates=repeats,seed=7202001,
                method='Paired resampling of complete odd audit sequences; pooled weighted moments recomputed for each replicate',
                limitation='Describes variability across these supplied audit sequences; repeated model development and hidden-test distribution differences are not covered.',
                comparisons={})
    for domain,name_domain in enumerate(DOMAINS):
        pair=np.array([score(m) for m in point[domain]])
        for candidate in range(2):
            for reference in range(2):
                g=gains[:,domain,candidate,reference]
                avg=g.mean(axis=1)
                key=f'{name_domain}_{MODELS[candidate+2]}_vs_{MODELS[reference]}'
                report['comparisons'][key]=dict(point_mean_gain=float(np.mean(pair[candidate+2]-pair[reference])),
                    mean_gain_interval95=np.quantile(avg,[.025,.975]).tolist(),
                    positive_mean_fraction=float(np.mean(avg>0)),
                    target_gain_intervals95=np.quantile(g,[.025,.975],axis=0).T.tolist())
    (RUN/f'{name}_audit_uncertainty.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(stage='bootstrap_complete',name=name,audit_sequences=len(values),replicates=repeats,
                         comparisons=report['comparisons'])),flush=True)

def fingerprint(paths):
    h=hashlib.sha256()
    for path in paths:
        with open(path,'rb') as f:
            for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    h.update(str(BASE.stat().st_size).encode())
    h.update(str(BASE.stat().st_mtime_ns).encode())
    return h.hexdigest()

def prediction_cache(args,folder,groups):
    import lightgbm as lgb
    missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return
    models=[lgb.Booster(model_file=str(MODEL/f'{args.name}_t{k}.txt')) for k in range(2)]
    with np.load(BASE,allow_pickle=False) as d:
        ids=d['group'];raw4=d['raw'];y=d['y'];scored=d['scored'];alternate=d['alternate']
        delta=d['fraction_1.0_ridge_1.0']
    if not np.all(ids[1:]>=ids[:-1]):raise ValueError('Existing cache groups are not sorted')
    starts=np.searchsorted(ids,np.arange(1874))
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet')
    columns=['step_in_seq','need_prediction','is_scored',*FEATURE_COLUMNS,'t0','t1']
    start=time.perf_counter()
    for pos,g in enumerate(missing):
        tab=pf.read_row_group(g,columns=columns,use_threads=False)
        steps=tab['step_in_seq'].to_numpy()
        need=tab['need_prediction'].to_numpy().astype(bool)
        official=tab['is_scored'].to_numpy().astype(bool)&need
        np.testing.assert_array_equal(steps,np.arange(20000))
        np.testing.assert_array_equal(need,steps>=99)
        rows=np.union1d(np.flatnonzero(official),np.arange(99,20000,20))
        a,b=starts[g:g+2]
        if b-a!=len(rows):raise ValueError(f'Cached row count mismatch for group {g}')
        np.testing.assert_array_equal(ids[a:b],g)
        yy=np.clip(np.column_stack([tab[k].to_numpy() for k in ('t0','t1')])[rows],-2,2)
        np.testing.assert_array_equal(yy,y[a:b])
        np.testing.assert_array_equal(official[rows],scored[a:b])
        np.testing.assert_array_equal((rows-99)%20==0,alternate[a:b])
        x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        features=np.empty((len(rows),FEATURE_COUNT+2),np.float32)
        features[:,:FEATURE_COUNT]=extract(x,rows)
        features[:,FEATURE_COUNT:]=raw4[a:b]
        tree=np.column_stack([model.predict(features,num_threads=1) for model in models]).astype(np.float32)
        raw6=raw4[a:b]+np.float32(.25)*delta[a:b]
        path=folder/f'{g:05d}.npz'
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,y=yy,raw4=raw4[a:b],raw6=raw6,tree=tree,steps=rows.astype(np.int16),
                 scored=scored[a:b],alternate=alternate[a:b],group=np.int16(g))
        os.replace(tmp,path)
        if (pos+1)%32==0 or pos+1==len(missing):
            status=dict(name=args.name,cached=len(groups)-len(missing)+pos+1,total=len(groups),
                        new=pos+1,seconds=round(time.perf_counter()-start,1))
            (RUN/f'{args.name}_status.json').write_text(json.dumps(status,indent=2))
            print(json.dumps(status),flush=True)
    del models,ids,raw4,y,scored,alternate,delta,pf
    gc.collect()

def select(folder,groups,provided,name,digest):
    blends=sorted(set((0.,.1,.25,.5,.75,1.,*[float(t['blend']) for t in provided['targets']])))
    grid=[dict(base=base,blend=blend) for base in ('submission4','submission6') for blend in blends]
    totals=np.zeros((len(grid),2,6),np.float64)
    chosen_groups=[g for g in groups if g%4==2]
    for g in chosen_groups:
        with np.load(folder/f'{g:05d}.npz') as d:
            keep=d['scored'];y=d['y'][keep];tree=d['tree'][keep]
            bases={'submission4':d['raw4'][keep],'submission6':d['raw6'][keep]}
        for i,cfg in enumerate(grid):
            p=bases[cfg['base']]+cfg['blend']*tree
            p=np.column_stack([calibrated(p[:,k],k) for k in range(2)])
            totals[i]+=moments(y,p)
    scores=np.array([score(m) for m in totals])
    targets=[]
    for k in range(2):
        best=int(np.argmax(scores[:,k]))
        targets.append(dict(target=k,**grid[best],selection_score=float(scores[best,k])))
    config=dict(name=name,fingerprint=digest,selection_rule='group % 4 == 2, official mask only',
                selection_sequences=len(chosen_groups),targets=targets,
                fixed_targets=[dict(target=k,base=t.get('base','submission4'),blend=float(t['blend']))
                               for k,t in enumerate(provided['targets'])],
                grid=[dict(**cfg,t0=float(scores[i,0]),t1=float(scores[i,1])) for i,cfg in enumerate(grid)])
    # This checkpoint is written BEFORE reading any odd group's targets for scoring.
    (RUN/f'{name}_frozen_selection.json').write_text(json.dumps(config,indent=2))
    print(json.dumps(dict(stage='selection_frozen',name=name,targets=targets)),flush=True)
    return config

def evaluate(folder,groups,provided,config,args):
    sequence_moments=np.zeros((len(groups),2,len(MODELS),2,6),np.float64)
    counts=np.zeros((len(groups),2),np.int64)
    for i,g in enumerate(groups):
        with np.load(folder/f'{g:05d}.npz') as d:
            y=d['y'];tree=d['tree'];raw4=d['raw4'];raw6=d['raw6']
            masks=(d['scored'],d['alternate'])
        bases={'submission4':raw4,'submission6':raw6}
        predictions=[np.column_stack([calibrated(raw[:,k],k) for k in range(2)]) for raw in (raw4,raw6)]
        for chosen in (config['fixed_targets'],config['targets']):
            predictions.append(np.column_stack([calibrated(bases[c['base']][:,k]+c['blend']*tree[:,k],k)
                                                 for k,c in enumerate(chosen)]))
        for j,mask in enumerate(masks):
            counts[i,j]=int(mask.sum())
            for m,p in enumerate(predictions):
                sequence_moments[i,j,m]=moments(y[mask],p[mask])
    group=np.array(groups,np.int16)
    report=dict(name=args.name,fingerprint=config['fingerprint'],training=provided,
                heldout_sequences=len(groups),intended_heldout_sequences=1404,
                all_intended_heldout_sequences=len(groups)==1404,
                training_groups_excluded=True,training_rule='group % 4 == 0',
                config=config,scores={},
                limitation='Repeatedly inspected supplied validation; hidden public/private score remains unknown. Choices frozen using only mod4==2 official rows before odd-sequence scoring.')
    splits={'selection':group%4==2,'audit':group%2==1,'heldout_combined':group%4!=0}
    for split,keep in splits.items():
        for j,domain in enumerate(DOMAINS):
            all_m=sequence_moments[keep,j].sum(axis=0)
            scores={model:dict(targets=score(all_m[k]),mean=float(np.mean(score(all_m[k])))) for k,model in enumerate(MODELS)}
            for model in ('fixed_tree','selected_tree'):
                scores[model]['gain_vs_submission4']=scores[model]['mean']-scores['submission4']['mean']
                scores[model]['gain_vs_submission6']=scores[model]['mean']-scores['submission6']['mean']
            report['scores'][f'{split}_{domain}']=dict(sequences=int(keep.sum()),rows=int(counts[keep,j].sum()),models=scores)
    np.savez(RUN/f'{args.name}_sequence_moments.npz',groups=group,counts=counts,moments=sequence_moments,
             domains=np.array(DOMAINS),models=np.array(MODELS))
    (RUN/f'{args.name}_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if len(groups)==1404:
        bootstrap(sequence_moments,group,args.name)

def main(args):
    threadpool_limits(1);RUN.mkdir(parents=True,exist_ok=True)
    paths=[MODEL/f'{args.name}_t{k}.txt' for k in range(2)]+[MODEL/f'{args.name}_selection.json']
    provided=json.loads(paths[-1].read_text())
    digest=fingerprint(paths)
    folder=RUN/args.name/digest[:16];folder.mkdir(parents=True,exist_ok=True)
    groups=[g for g in range(min(args.groups,1873)) if g%4!=0]
    if not groups or not any(g%4==2 for g in groups):raise ValueError('No selection groups requested')
    (folder/'manifest.json').write_text(json.dumps(dict(name=args.name,fingerprint=digest,source=str(BASE),
                                                     models=[str(p) for p in paths]),indent=2))
    prediction_cache(args,folder,groups)
    config=select(folder,groups,provided,args.name,digest)
    evaluate(folder,groups,provided,config,args)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='pilot');p.add_argument('--groups',type=int,default=1873)
    main(p.parse_args())
