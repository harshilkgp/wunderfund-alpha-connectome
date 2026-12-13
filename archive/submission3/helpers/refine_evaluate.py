"""Evaluate actual autoregressive GRU rollout and nonlinear-head candidates."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission3.helpers.refine_train import ResidualHead
from submission3.helpers.refine_features import ROOT,RUN,initialize,prepare
from submission3.helpers.refine_export import gru_source,dynamic_backbone
from submission2.helpers.improve_model import extract
from utils import weighted_pearson

def evaluate(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    threadpool_limits(1)
    transforms=initialize()
    state=torch.load(RUN/'training.pt',map_location='cpu',weights_only=False)
    heads={}
    for key in (() if args.linear_only else ('head','ema_h')):
        heads[key]=ResidualHead().eval()
        heads[key].load_state_dict(state[key])
    gru_paths={}
    if not args.head_only and not args.linear_only:
        for blend in (.25,.5,1.):
            name=f'gru_ema_{blend}'
            gru_paths[name]=gru_source(state['ema_g'],RUN/f'{name}.onnx',blend)
    groups=np.arange(1873)
    if args.limit:
        # Early screening uses only the selection half, never audit groups.
        groups=np.random.default_rng(837).permutation(groups[groups%2==0])[:args.limit]
    local=threading.local()
    linears={}
    if args.linear or args.linear_only:
        with np.load(ROOT/'runs/uncompressed_v3/readouts.npz') as models:
            linears={f'linear_{k}':v.copy() for k,v in models.items()}
    def worker(group):
        if not hasattr(local,'sessions'):
            local.sessions={k:dynamic_backbone(v) for k,v in gru_paths.items()}
        data=prepare(int(group),ROOT/'datasets/valid.parquet',transforms,False)
        mask=data['mask']
        result={'group':int(group),'y':data['y'][mask],'reference':data['reference'][mask]}
        with torch.no_grad():
            for key,head in heads.items():
                predictions=[]
                for start in range(0,20000,4096):
                    predictions.append(head(torch.from_numpy(data['features'][start:start+4096])).numpy())
                result[key]=(data['reference']+np.concatenate(predictions))[mask]
        for key,session in local.sessions.items():
            f,_=extract(session,data['x'])
            result[key]=(f@transforms['coef'])[mask]
        for key,coef in linears.items():
            result[key]=(data['raw_features']@coef)[mask]
        return result
    records=[]
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # A bounded queue prevents completed futures retaining 20k-row features.
        for pos in range(0,len(groups),args.workers):
            records.extend(pool.map(worker,groups[pos:pos+args.workers]))
            if len(records)%16==0 or len(records)==len(groups):
                print(json.dumps({'event':'validation','sequences':len(records),'elapsed':round(time.perf_counter()-started,1)}),flush=True)
    data={key:np.concatenate([r[key] for r in records]) for key in records[0] if key!='group'}
    data['group']=np.concatenate([np.full(len(r['y']),r['group']) for r in records])
    filename='pilot_predictions.npz' if args.limit else 'validation_predictions.npz'
    np.savez(RUN/filename,**data)
    select(data,state,args.limit)

def score(y,p):
    return [weighted_pearson(y[:,k],p[:,k]) for k in range(2)]

def select(data,state,pilot):
    selection=data['group']%2==0
    audit=~selection
    report={'training_sequences':len(state['groups']),'validation_sequences':len(np.unique(data['group'])),
            'pilot':bool(pilot),'reference':{},'candidates':{}}
    if any(k.startswith('linear_') for k in data):
        report['linear_training']=json.loads((ROOT/'runs/uncompressed_v3/training_coverage.json').read_text())
    masks={'selection':selection,'full':np.ones(len(selection),bool)}
    if audit.any(): masks['audit']=audit
    for name,mask in masks.items(): report['reference'][name]=score(data['y'][mask],data['reference'][mask])
    for key in data:
        if key in ('group','y','reference'): continue
        chosen={}
        prediction=np.zeros_like(data['reference'])
        for k in range(2):
            best=(-float('inf'),None)
            blends=(0.,.25,.5,.75,1.) if key in ('head','ema_h') or key.startswith('linear_') else (1.,)
            for blend in blends:
                p=data['reference'][:,k]+blend*(data[key][:,k]-data['reference'][:,k])
                for scale in (.75,1.,1.25):
                    value=weighted_pearson(data['y'][selection,k],p[selection]*scale)
                    if value>best[0]: best=(value,(blend,scale))
            blend,scale=best[1]
            prediction[:,k]=(data['reference'][:,k]+blend*(data[key][:,k]-data['reference'][:,k]))*scale
            chosen[f't{k}']={'blend':blend,'scale':scale}
        for name,mask in masks.items(): chosen[name]=score(data['y'][mask],prediction[mask])
        report['candidates'][key]=chosen
    linear_keys=[key for key in report['candidates'] if key.startswith('linear_')]
    if linear_keys:
        best={}
        sources=[]
        for k in range(2):
            source=max(linear_keys,key=lambda key:report['candidates'][key]['selection'][k])
            sources.append(source)
            best[f't{k}']=dict(report['candidates'][source][f't{k}'],source=source)
        for name in masks:
            best[name]=[report['candidates'][sources[k]][name][k] for k in range(2)]
        report['candidates']['linear_best']=best
        # Both families share the same frozen GRU/features, so their combination
        # requires only one recurrent encoder at deployment.
        for head_key in ('head','ema_h'):
            if head_key not in data: continue
            combo={}
            prediction=np.empty_like(data['reference'])
            for k in range(2):
                config=best[f't{k}']
                linear=(data['reference'][:,k]+config['blend']*(
                    data[config['source']][:,k]-data['reference'][:,k]))*config['scale']
                correction=data[head_key][:,k]-data['reference'][:,k]
                optimum=(-float('inf'),None)
                for neural_blend in (0.,.25,.5,.75,1.):
                    p=linear+neural_blend*correction
                    for scale in (.75,1.,1.25):
                        value=weighted_pearson(data['y'][selection,k],p[selection]*scale)
                        if value>optimum[0]: optimum=(value,(neural_blend,scale))
                neural_blend,scale=optimum[1]
                combo[f't{k}']={'source':config['source'],'linear_blend':config['blend'],
                    'linear_scale':config['scale'],'blend':neural_blend,'scale':scale}
                prediction[:,k]=(linear+neural_blend*correction)*scale
            for name,mask in masks.items(): combo[name]=score(data['y'][mask],prediction[mask])
            report['candidates']['combo_'+head_key]=combo
    output=RUN/('pilot_report.json' if pilot else 'validation_report.json')
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--head-only',action='store_true')
    p.add_argument('--linear',action='store_true')
    p.add_argument('--linear-only',action='store_true')
    evaluate(p.parse_args())
