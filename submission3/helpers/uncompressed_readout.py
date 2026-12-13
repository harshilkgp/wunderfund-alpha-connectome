"""Refit all 625 original temporal features without PCA, preserving prefix stats."""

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
import shutil
import threading
import time
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission2.helpers.improve_model import ROOT,backbone,extract,read_group,save_stats

RUN=ROOT/'runs/uncompressed_v3'
local=threading.local()

def worker(groups):
    if not hasattr(local,'session'):
        local.session=backbone()
        local.pf=pq.ParquetFile(ROOT/'datasets/train.parquet')
    a=np.zeros((2,625,625),np.float64)
    b=np.zeros((2,625),np.float64)
    for group in groups:
        _,_,need,x,y=read_group(local.pf,group)
        features,_=extract(local.session,x)
        f=features[need]
        y=np.clip(y[need],-2,2)
        for k in range(2):
            weights=np.abs(y[:,k])
            fw=f*np.sqrt(weights[:,None])
            a[k]+=fw.T@fw
            b[k]+=f.T@(weights*y[:,k])
    return groups,a,b

def solve(path):
    with np.load(path) as data:
        a,b,groups=data['a'],data['b'],data['groups']
    models={}
    for ridge in (.00001,.0001,.001,.01,.1):
        c=[]
        for k in range(2):
            norm=np.sqrt(np.maximum(np.diag(a[k]),1e-8))
            gram=a[k]/norm[:,None]/norm[None,:]
            penalty=np.eye(625)*ridge
            penalty[0,0]=0
            c.append(np.linalg.solve(gram+penalty,b[k]/norm)/norm)
        models[f'ridge_{ridge}']=np.stack(c,axis=1).astype(np.float32)
    np.savez(RUN/'readouts.npz',**models)
    (RUN/'training_coverage.json').write_text(json.dumps({
        'sequences':len(groups),'input_rows':len(groups)*20000,'target_rows':len(groups)*19901,
        'all_training_sequences':np.array_equal(np.sort(groups),np.arange(10607)),
        'method':'Uncompressed 625-feature weighted ridge readout; frozen supplied GRU',
        'preserved_prefix_sequences':3168},indent=2))

def train(args):
    threadpool_limits(1)
    RUN.mkdir(exist_ok=True)
    path=RUN/'training_stats.npz'
    if not path.exists():
        shutil.copy2(ROOT/'runs/temporal_readout/full_feature_prefix_stats.npz',path)
    with np.load(path) as data:
        a,b,done,rows=data['a'],data['b'],set(data['groups'].tolist()),int(data['rows'])
    order=[g for g in np.random.default_rng(292).permutation(10607).tolist() if g not in done]
    if args.limit: order=order[:args.limit]
    batches=[order[i:i+4] for i in range(0,len(order),4)]
    start=time.perf_counter()
    before=len(done)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0,len(batches),args.workers):
            for groups,aa,bb in pool.map(worker,batches[offset:offset+args.workers]):
                a+=aa
                b+=bb
                done.update(groups)
                rows+=len(groups)*19901
            save_stats(path,a,b,done,rows)
            elapsed=time.perf_counter()-start
            report={'sequences':len(done),'elapsed_seconds':round(elapsed,1),
                    'estimated_remaining_minutes':round((10607-len(done))*elapsed/max(len(done)-before,1)/60,1)}
            print(json.dumps(report),flush=True)
            with (RUN/'training_log.jsonl').open('a') as log: log.write(json.dumps(report)+'\n')
    solve(path)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit',type=int,default=0)
    train(parser.parse_args())
