"""Causal GRU/output-history residual experiment with global target weights."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,time,threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission6.helpers.features import ema,weights
from submission3.helpers.refine_features import encoder
from submission2.helpers.improve_model import read_group
from utils import weighted_pearson
RUN=ROOT/'runs/v7_history';LOCAL=threading.local();SPANS=(2,8,32,128,512,2048);LAGS=(1,4,16,64)

def projections():
    RUN.mkdir(exist_ok=True,parents=True)
    path=RUN/'projections.npz'
    if path.exists():return dict(np.load(path))
    with np.load(ROOT/'runs/rich_v6/statistics.npz') as p:
        a=p['a'];b=p['b']
    pooled=(a[0]/a[0,0,0]+a[1]/a[1,0,0])/2
    mean=pooled[0,3:131];cov=pooled[3:131,3:131]-np.outer(mean,mean)
    val,vec=np.linalg.eigh(cov)
    p0=vec[:,-14:]/np.sqrt(np.maximum(val[-14:],1e-6))
    ridge=np.linalg.solve(cov+.01*np.eye(128),b[:,3:131].T/np.maximum(a[:,0,0],1e-9))
    p0=np.column_stack([p0,ridge])
    with np.load(ROOT/'runs/temporal_readout/full_feature_prefix_stats.npz') as p:a=p['a']
    pooled=(a[0]/a[0,0,0]+a[1]/a[1,0,0])/2
    mean=pooled[0,113:241];cov=pooled[113:241,113:241]-np.outer(mean,mean)
    val,vec=np.linalg.eigh(cov);p1=vec[:,-12:]/np.sqrt(np.maximum(val[-12:],1e-6))
    w=weights();p1=np.column_stack([p1,w['trained_readout'][113:241],w['onnx::MatMul_186']])
    np.savez(path,p0=p0.astype(np.float32),p1=p1.astype(np.float32))
    return dict(np.load(path))

def extract(group,split,proj):
    if not hasattr(LOCAL,'session'):
        LOCAL.session=encoder();LOCAL.w=weights();LOCAL.files={};LOCAL.r=dict(np.load(ROOT/'submission6/readout.npz'))
    if split not in LOCAL.files:LOCAL.files[split]=pq.ParquetFile(ROOT/'datasets'/f'{split}.parquet')
    tab,seq,need,x,y=read_group(LOCAL.files[split],int(group));w=LOCAL.w;r=LOCAL.r
    zero=np.zeros((1,1,128),np.float32)
    base,h,h0=LOCAL.session.run(['prediction','/blocks.1/gru/Transpose_output_0','/blocks.0/gru/Squeeze_output_0'],{'features':x[None],'hidden_0':zero,'hidden_1':zero})
    base,h,h0=base[0],h[0],h0[:,0]
    clipped=np.clip(x,-6,6);fast=clipped-ema(clipped,32);slow=clipped-ema(clipped,512);a=clipped[:,104:112]
    f=np.concatenate([np.ones((20000,1),np.float32),clipped,h,fast,slow,(a < -5).astype(np.float32),a*a,(a[:,:,None]*base[:,None,:]).reshape(20000,16),h*h],axis=1)
    projected=clipped@w['extra_projection'];extra=np.concatenate([projected-ema(projected,s) for s in (8,128,2048)],axis=1)
    hidden=np.maximum(np.concatenate([f,extra],axis=1)@w['head_w0']+w['head_b0'],0);hidden=np.maximum(hidden@w['head_w1']+w['head_b1'],0)
    raw4=f@w['trained_readout']+hidden@w['head_w2']+w['head_b2']
    delta=np.concatenate([np.zeros((1,112),np.float32),np.diff(clipped,axis=0)])
    rich=np.concatenate([np.ones((20000,1),np.float32),raw4,h0,h0*h0,delta,*[clipped-ema(clipped,s) for s in (8,128,2048)]],axis=1)
    raw=raw4+(rich@r['coef'])*r['blends'];old=r['scales']*np.sign(raw)*np.abs(raw)**r['powers']
    z=np.concatenate([raw,base,h0@proj['p0'],h@proj['p1']],axis=1)
    history=[np.ones((20000,1),np.float32),z]+[z-ema(z,s) for s in SPANS]
    for lag in LAGS:history.append(raw-np.concatenate([np.repeat(raw[:1],lag,axis=0),raw[:-lag]],axis=0))
    features=np.concatenate(history,axis=1)
    scored=need & tab['is_scored'].to_numpy() if 'is_scored' in tab.column_names else need
    return {'f':features,'raw':raw,'old':old,'old4':w['output_scale']*np.sign(raw4)*np.abs(raw4)**w['output_power'],'y':np.clip(y,-2,2),'scored':scored}

def fit(args):
    threadpool_limits(1);proj=projections();groups=np.random.default_rng(7107).permutation(10607)[:args.train_groups]
    path=RUN/'statistics.npz';done=set();aa=bb=None
    if path.exists():
        with np.load(path) as p:aa=p['a'];bb=p['b'];done=set(p['groups'].tolist())
    def worker(g):
        d=extract(int(g),'train',proj);ix=np.sort(np.random.default_rng(701000+g).choice(np.arange(99,20000),args.samples,replace=False))
        f=d['f'][ix].astype(np.float64);y=d['y'][ix];res=y-d['raw'][ix];a=[];b=[]
        for k in range(2):
            weight=np.abs(y[:,k]);a.append(f.T@(f*weight[:,None]));b.append(f.T@(weight*res[:,k]))
        return int(g),np.array(a),np.array(b)
    todo=[g for g in groups if g not in done];start=time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(todo),args.workers):
            for g,a,b in pool.map(worker,todo[pos:pos+args.workers]):
                if aa is None:aa=np.zeros_like(a);bb=np.zeros_like(b)
                aa+=a;bb+=b;done.add(g)
            if pos%(args.workers*8)==0 or pos+args.workers>=len(todo):
                np.savez(RUN/'statistics.tmp.npz',a=aa,b=bb,groups=np.array(sorted(done)),samples=args.samples);os.replace(RUN/'statistics.tmp.npz',path)
                print(json.dumps({'event':'fit','groups':len(done),'requested':len(groups),'seconds':round(time.time()-start,1)}),flush=True)
    models={};width=36
    output_indices=np.r_[0,np.concatenate([np.arange(1+s*width,1+s*width+4) for s in range(7)]),np.arange(1+7*width,aa.shape[1])]
    for family,indices in [('all',np.arange(aa.shape[1])),('output',output_indices)]:
        for penalty in (.0001,.001,.01,.1,1.):
            c=[]
            for k in range(2):
                a=aa[k][np.ix_(indices,indices)];b=bb[k,indices]
                scale=np.sqrt(np.maximum(np.diag(a),1e-9));matrix=a/scale[:,None]/scale[None,:];reg=np.eye(len(scale))*penalty;reg[0,0]=0
                coef=np.zeros(aa.shape[1]);coef[indices]=np.linalg.solve(matrix+reg,b/scale)/scale;c.append(coef)
            models[f'{family}_ridge_{penalty}']=np.array(c,np.float32).T
    np.savez(RUN/'readouts.npz',**models)

def evaluate(args):
    threadpool_limits(1);proj=projections();models=dict(np.load(RUN/'readouts.npz'));groups=np.arange(args.valid_groups*2);records=[]
    def worker(g):
        d=extract(int(g),'valid',proj);ix=np.union1d(np.flatnonzero(d['scored']),np.arange(99,20000,20));r={k:d[k][ix] for k in ('y','raw','old','old4','scored')}
        r['alternate']=(ix-99)%20==0;r['group']=np.full(len(ix),g,np.int16)
        for name,c in models.items():r[name]=d['f'][ix]@c
        return r
    start=time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(groups),args.workers):
            records.extend(pool.map(worker,groups[pos:pos+args.workers]))
            if pos%(args.workers*8)==0 or pos+args.workers>=len(groups):print(json.dumps({'event':'evaluate','groups':len(records),'requested':len(groups),'seconds':round(time.time()-start,1)}),flush=True)
    data={k:np.concatenate([r[k] for r in records]) for k in records[0]};np.savez(RUN/'validation.npz',**data)
    chosen=[];p=np.zeros_like(data['raw']);select=data['scored']&(data['group']%4==2)
    for k in range(2):
        best=(-np.inf,None)
        for source in models:
            for blend in (0.,.25,.5,1.):
                z=data['raw'][select,k]+blend*data[source][select,k]
                for scale in (.75,1.,1.25,1.5):
                    power=1. if k==0 else .85;score=weighted_pearson(data['y'][select,k],scale*np.sign(z)*np.abs(z)**power)
                    if score>best[0]:best=(score,dict(source=source,blend=blend,scale=scale,power=power))
        cfg=best[1];chosen.append(cfg);z=data['raw'][:,k]+cfg['blend']*data[cfg['source']][:,k];p[:,k]=cfg['scale']*np.sign(z)*np.abs(z)**cfg['power']
    heldout=data['group']%4!=0
    report={'chosen':chosen,'valid_groups':len(groups),'selection_rule':'group % 4 == 2','audit_rule':'group % 2 == 1','scores':{}}
    for split,mask in [('selection',select),('audit',data['scored']&(data['group']%2==1)),('heldout',data['scored']&heldout),('alternate',data['alternate']&heldout),('audit_alternate',data['alternate']&(data['group']%2==1))]:
        scores={key:[weighted_pearson(data['y'][mask,k],value[mask,k]) for k in range(2)] for key,value in [('old4',data['old4']),('old6',data['old']),('new',p)]};scores['gain']=float(np.mean(scores['new'])-np.mean(scores['old6']));report['scores'][split]=scores
    (RUN/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','evaluate']);p.add_argument('--train-groups',type=int,default=256);p.add_argument('--valid-groups',type=int,default=64);p.add_argument('--samples',type=int,default=512);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();RUN.mkdir(exist_ok=True,parents=True);{'fit':fit,'evaluate':evaluate}[a.action](a)
