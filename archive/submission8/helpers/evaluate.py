"""Select one new TCN on even groups; audit frozen settings on odd groups.

This is the standalone selection stage. Optional adaptation fits separate valid
groups%4==0; joint.py adds the final alternate-moment constraint before audit.
"""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,hashlib,json,time,gc
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission8.helpers.data import RUN,Reader,features,normalizer,splits
from submission8.helpers.model import TemporalNet
from utils import GlobalAccumulator


def moments(y,p,clip=True):
    y=np.clip(y,-2,2).astype(np.float64);p=(np.clip(p,-2,2) if clip else p).astype(np.float64);w=abs(y)
    return np.stack([w.sum(0),(w*y).sum(0),(w*y*y).sum(0),(w*p).sum(0),
                     (w*p*p).sum(0),(w*y*p).sum(0)],axis=-1)


def score(m):
    w,wy,wyy,wp,wpp,wyp=np.moveaxis(m,-1,0)
    w=np.maximum(w,1e-20)
    vy=np.maximum(wyy/w-(wy/w)**2,0);vp=np.maximum(wpp/w-(wp/w)**2,0)
    return np.where((vy>1e-16)&(vp>1e-16),(wyp/w-wy*wp/w**2)/np.sqrt(np.maximum(vy*vp,1e-40)),0)


def calibrate(p,config):
    return (np.sign(p)*np.abs(p)**np.asarray(config['powers'],np.float32)*
            np.asarray(config['scales'],np.float32)).astype(np.float32)


def candidate_states():
    result={}
    for epoch in (1,2):
        path=RUN/f'epoch_{epoch}.pt'
        if not path.exists():continue
        s=torch.load(path,map_location='cpu',weights_only=False)
        for source in ('model','ema'):result[f'epoch{epoch}_{source}']=s[source]
    if 'epoch1_model' in result and 'epoch2_model' in result:
        result['averaged_weights']={k:.25*result['epoch1_model'][k]+.75*result['epoch2_model'][k] for k in result['epoch2_model']}
    if (RUN/'late_average.pt').exists():
        s=torch.load(RUN/'late_average.pt',map_location='cpu',weights_only=False)
        if s['finished'] and len(s['samples'])>=2:result['late_average']=s['model']
    for epoch in (1,2):
        path=RUN/f'adapt_epoch_{epoch}.pt'
        if path.exists():
            s=torch.load(path,map_location='cpu',weights_only=False)
            for source in ('model','ema'):result[f'adapt_epoch{epoch}_{source}']=s[source]
    for name in ('full','half'):
        path=RUN/f'head_refit_{name}.pt'
        if path.exists():result[f'refit_head_{name}']=torch.load(path,map_location='cpu',weights_only=False)['model']
    if not result:raise ValueError('No completed training epoch')
    return result


def cache(states,norm,groups):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256()
    for name,state in states.items():
        digest.update(name.encode())
        for key,tensor in state.items():digest.update(key.encode());digest.update(tensor.numpy().tobytes())
    for k in ('mean','std'):digest.update(norm[k].tobytes())
    fingerprint=digest.hexdigest();manifest=folder/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint']!=fingerprint:
        raise ValueError('Selection cache belongs to different weights; use a new cache directory')
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,candidates=list(states)),indent=2))
    missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder,fingerprint
    nets={}
    for name,state in states.items():
        net=TemporalNet();net.load_state_dict(state);net.eval();nets[name]=net
    reader=Reader('valid');started=time.perf_counter()
    for i,g in enumerate(missing):
        x,y,mask=reader.read(g);f=features(x,norm)
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        rows=np.flatnonzero(mask|alt)
        d=dict(y=y[rows],scored=mask[rows],alternate=alt[rows],rows=rows.astype(np.int16))
        with torch.no_grad():
            xt=torch.from_numpy(f[None])
            for name,net in nets.items():d[name]=net(xt)[0].numpy()[0,rows].copy()
        path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**d);os.replace(tmp,path)
        if (i+1)%16==0 or i+1==len(missing):
            event=dict(phase='selection_predictions',new_sequences=i+1,sequences=len(groups)-len(missing)+i+1,
                       total=len(groups),seconds=round(time.perf_counter()-started,1))
            (RUN/'evaluation_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
    del reader,nets;gc.collect();return folder,fingerprint


def select(states,norm,groups):
    folder,digest=cache(states,norm,groups)
    # Positive affine scaling matters here only because the official metric
    # clips submitted predictions. This modest grid also tests mild curvature.
    grid=[dict(scale=s,power=p) for p in (.85,1.,1.15) for s in (.5,.75,1.,1.25,1.5)]
    totals=np.zeros((len(states),len(grid),2,6),np.float64)
    for g in groups:
        with np.load(folder/f'{g:05d}.npz',allow_pickle=False) as d:
            mask=d['scored'];y=d['y'][mask]
            for i,name in enumerate(states):
                raw=d[name][mask]
                for j,cfg in enumerate(grid):totals[i,j]+=moments(y,cfg['scale']*np.sign(raw)*abs(raw)**cfg['power'])
    scores=score(totals);candidates=[]
    for i,name in enumerate(states):
        choices=np.argmax(scores[i],axis=0)
        candidates.append(dict(name=name,scales=[grid[j]['scale'] for j in choices],powers=[grid[j]['power'] for j in choices],
            selection_target_scores=[float(scores[i,choices[k],k]) for k in range(2)],
            selection_score=float(np.mean([scores[i,choices[k],k] for k in range(2)]))))
    chosen=max(candidates,key=lambda d:d['selection_score'])
    config=dict(**chosen,selection_groups=groups.tolist(),selection_rule='Complete sequences with group % 4 == 2, official mask',
                candidates=candidates,fingerprint=digest,calibration_grid=grid,
                audit_rule='Odd validation sequence groups; settings frozen before audit calculation',
                original_train_holdout_rule='Seed 82101, 1061 independent original-train sequences excluded from all new-model fitting')
    # Persist the choice before reading or scoring odd audit groups.
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));print(json.dumps(dict(phase='selection_frozen',**chosen)),flush=True)
    return config


def old4_cache():
    path=ROOT/'runs/refinement_v3/validation_predictions.npz'
    with np.load(path,allow_pickle=False) as d:
        y=d['y'];ids=d['group'];head=d['head'];ref=d['reference'];linear=d['linear_ridge_0.1'] if 'linear_ridge_0.1' in d else d['linear_ridge0.1']
    p=np.column_stack([(linear[:,0]+.5*(head[:,0]-ref[:,0]))*1.5,np.sign(head[:,1])*abs(head[:,1])**.85]).astype(np.float32)
    if not np.all(ids[1:]>=ids[:-1]):raise ValueError('Old prediction cache is not sorted')
    starts=np.searchsorted(ids,np.arange(1874));return y,p,starts


def audit(state,norm,config,groups,holdout_count=128):
    net=TemporalNet();net.load_state_dict(state);net.eval();reader=Reader('valid')
    old_y,old_p,starts=old4_cache();records=[];started=time.perf_counter()
    official=GlobalAccumulator();alternate=GlobalAccumulator()
    for i,g in enumerate(groups):
        x,y,mask=reader.read(g);f=features(x,norm)
        with torch.no_grad():p=calibrate(net(torch.from_numpy(f[None]))[0].numpy()[0],config)
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        official.add(y,p,mask);alternate.add(y,p,alt)
        a,b=starts[g:g+2];np.testing.assert_array_equal(y[mask],old_y[a:b])
        m=np.stack([moments(y[mask],p[mask]),moments(y[mask],old_p[a:b])])
        records.append(dict(group=int(g),official=m,every20=moments(y[alt],p[alt]),official_rows=int(mask.sum())))
        if (i+1)%32==0 or i+1==len(groups):
            event=dict(phase='frozen_audit',sequences=i+1,total=len(groups),seconds=round(time.perf_counter()-started,1))
            (RUN/'evaluation_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
    del reader,old_y,old_p;gc.collect()
    values=np.stack([r['official'] for r in records]);per_side=score(values.sum(0));gain=float(np.mean(per_side[0]-per_side[1]))
    rng=np.random.default_rng(82103);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(float(np.mean(s[0]-s[1])))
    report=dict(candidate=config['name'],scales=config['scales'],powers=config['powers'],
        audit_sequences=len(groups),official=official.result(),every20=alternate.result(),
        old_submission4=dict(t0=float(per_side[1,0]),t1=float(per_side[1,1]),weighted_pearson=float(per_side[1].mean())),
        audit_gain_vs_submission4=gain,paired_sequence_bootstrap_gain_interval95=np.quantile(draws,[.025,.975]).tolist(),
        public_leaderboard_score=None,requested_score_verified=False,
        limitation='The supplied validation set has been repeatedly examined; this audit cannot establish a hidden-test gain.')
    np.savez(RUN/'audit_moments.npz',groups=groups,official=values,every20=np.stack([r['every20'] for r in records]))
    # Independent rows from the original train distribution; the new model has
    # seen neither these labels nor their input-normalization statistics.
    reader=Reader('train');_,holdout=splits();holdout=holdout[:holdout_count]
    allrows=GlobalAccumulator();every20=GlobalAccumulator()
    for g in holdout:
        x,y,mask=reader.read(g);f=features(x,norm)
        with torch.no_grad():p=calibrate(net(torch.from_numpy(f[None]))[0].numpy()[0],config)
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        allrows.add(y,p,mask);every20.add(y,p,alt)
    report['original_train_holdout']=dict(groups=holdout.tolist(),all_required_rows=allrows.result(),every20=every20.result())
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection-limit',type=int,default=0);p.add_argument('--audit-limit',type=int,default=0);p.add_argument('--holdout-count',type=int,default=128)
    a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1);threadpool_limits(1,user_api='blas')
    torch.set_flush_denormal(True)
    states=candidate_states();norm=normalizer();groups=np.arange(2,1873,4)
    if a.selection_limit:groups=np.random.default_rng(82104).permutation(groups)[:a.selection_limit]
    config=select(states,norm,groups)
    groups=np.arange(1,1873,2)
    if a.audit_limit:groups=groups[:a.audit_limit]
    return config,audit(states[config['name']],norm,config,groups,a.holdout_count)


if __name__=='__main__':main()
