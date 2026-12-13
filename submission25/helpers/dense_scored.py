"""Densely sample scored fit-domain rows rather than uniform validation rows."""
from core import *
import torch
import psutil
import gc
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from submission22.helpers.evaluate import Data as FullData
from submission21.helpers.fast_features import FastEncoder


def extract():
    folder=RUN/'dense_fit_sequences'
    folder.mkdir(exist_ok=True)
    data=FullData()
    mean,std,coef=fixed()
    groups=[g for g in range(0,1873,4) if not (folder/f'{g:05d}.npz').exists()]
    def work(g):
        f,base,y,masks,rows=data.valid(g)
        keep=np.flatnonzero(masks[0]&(rows>=99))[::2]
        f=f[keep]
        z=np.clip((f-mean)/std,-8,8)
        return dict(q=np.rint(z*128).astype(np.int16),base=base[keep],y=y[keep],
                    linear=(z@coef[:,:DIM].T+coef[:,DIM]).astype(np.float32),rows=rows[keep].astype(np.int16))
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending={i:pool.submit(work,g) for i,g in enumerate(groups[:8])}
        for i,g in enumerate(groups):
            value=pending.pop(i).result()
            if i+8<len(groups):pending[i+8]=pool.submit(work,groups[i+8])
            path=folder/f'{g:05d}.npz'
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,**value)
            atomic_replace(tmp,path)
            if (i+1)%32==0 or i+1==len(groups):
                event('dense_scored_fit_features',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def assemble(folder):
    cache=RUN/'dense_fit'
    cache.mkdir(exist_ok=True)
    planpath=cache/'plan.json'
    if (cache/'complete.json').exists():return json.loads(planpath.read_text())
    original=json.loads((OLD/'cache_plan.json').read_text())['original_fit_rows']
    indices=np.arange(0,original,4,dtype=np.int64)
    counts=[]
    for g in range(0,1873,4):
        with np.load(folder/f'{g:05d}.npz') as z:counts.append(len(z['y']))
    n=len(indices)+sum(counts)
    specs=dict(q=((n,DIM),np.int16),base=((n,2),np.float32),y=((n,2),np.float32),
               linear=((n,2),np.float32),source=((n,),np.float32))
    arrays={key:np.lib.format.open_memmap(cache/f'{key}.npy',mode='w+',shape=shape,dtype=dtype)
            for key,(shape,dtype) in specs.items()}
    mean,std,coef=fixed()
    yy=np.load(DATA/'train_cache/y.npy',mmap_mode='r')
    ww=np.load(DATA/'focused_weights.npy',mmap_mode='r')
    for a in range(0,len(indices),4096):
        b=min(a+4096,len(indices))
        ix=indices[a:b]
        f=packed_cache(ix)
        z=np.clip((f-mean)/std,-8,8)
        arrays['q'][a:b]=np.rint(z*128).astype(np.int16)
        arrays['base'][a:b]=f[:,-2:]
        arrays['y'][a:b]=yy[ix]
        arrays['linear'][a:b]=(z@coef[:,:DIM].T+coef[:,DIM]).astype(np.float32)
        arrays['source'][a:b]=.25*ww[ix]
    offset=len(indices)
    for i,g in enumerate(range(0,1873,4)):
        with np.load(folder/f'{g:05d}.npz') as z:
            nseq=counts[i]
            for key in ('q','base','y','linear'):arrays[key][offset:offset+nseq]=z[key]
            arrays['source'][offset:offset+nseq]=1.
            offset+=nseq
        if (i+1)%64==0:
            for v in arrays.values():v.flush();v._mmap.close()
            arrays={key:np.load(cache/f'{key}.npy',mmap_mode='r+') for key in specs}
    for v in arrays.values():v.flush();v._mmap.close()
    yy._mmap.close();ww._mmap.close()
    plan=dict(rows=offset,original_rows=len(indices),dense_scored_rows=sum(counts),valid_fit_sequences=469,
              row_rule='Every second scored row, within fitting groups%4==0 only; original32/sequence',
              original_multiplier=.25,inference_mask=False,selection_or_audit_labels=False)
    planpath.write_text(json.dumps(plan,indent=2))
    (cache/'complete.json').write_text(json.dumps(plan,indent=2))
    event('dense_scored_fit_cache_complete',**plan)
    return plan


class Features(lgb.Sequence):
    batch_size=2048
    def __init__(self):self.path=RUN/'dense_fit/q.npy';self.calls=0;self.open()
    def open(self):self.q=np.load(self.path,mmap_mode='r')
    def __len__(self):return len(self.q)
    def __getitem__(self,key):
        value=np.array(self.q[key],np.float32)/128
        self.calls+=1
        if self.calls%64==0:self.q._mmap.close();self.open()
        return value.astype(np.float64) if value.ndim==1 else value


def train(plan):
    cache=RUN/'dense_fit'
    params=json.loads((RUN/'domain_objective.json').read_text())['params']
    params.update(num_threads=4,seed=250243,min_data_in_leaf=1000,max_depth=4,num_leaves=16)
    binary=RUN/'scored.bin'
    if not binary.exists():
        event('dense_scored_binning',rows=plan['rows'])
        source=Features()
        ds=lgb.Dataset(source,label=np.zeros(plan['rows']),params=params,free_raw_data=True)
        ds.construct();ds.save_binary(str(binary))
        source.q._mmap.close();del source,ds;gc.collect()
    y=np.array(np.load(cache/'y.npy',mmap_mode='r'),np.float64)
    base=np.array(np.load(cache/'base.npy',mmap_mode='r'),np.float64)
    linear=np.array(np.load(cache/'linear.npy',mmap_mode='r'),np.float64)
    source=np.array(np.load(cache/'source.npy',mmap_mode='r'),np.float64)
    w=source[:,None]*abs(y)
    clipped=np.clip(base,-2,2)
    total=w.sum(0)
    my=(w*y).sum(0)/total
    mp=(w*clipped).sum(0)/total
    vp=(w*(clipped-mp)**2).sum(0)/total
    cov=(w*(y-my)*(clipped-mp)).sum(0)/total
    beta=vp/cov
    bias=mp-beta*my
    active=(abs(base)<2).astype(np.float64)
    target=active/(active+.02)*(y*beta+bias-base)-linear
    weights=w*(active+.02)
    (RUN/'scored_objective.json').write_text(json.dumps(dict(plan=plan,params=params,beta=beta.tolist(),bias=bias.tolist()),indent=2))
    ds=lgb.Dataset(str(binary),params=params,free_raw_data=True);ds.construct()
    for k in (0,1):
        done=RUN/f'scored_target{k}_complete.json'
        if done.exists():continue
        ds.set_label(target[:,k]);ds.set_weight(weights[:,k]);ds.set_init_score(np.zeros(len(y)))
        path=RUN/f'scored_target{k}.txt';start=time.perf_counter()
        event('dense_scored_training_start',target=k,rows=len(y),depth=params['max_depth'],leaves=params['num_leaves'])
        def callback(env):
            if (env.iteration+1)%64==0:
                env.model.save_model(str(path))
                event('dense_scored_training',target=k,trees=env.iteration+1,total=512,seconds=round(time.perf_counter()-start,1))
        callback.order=20
        model=lgb.train(params,ds,num_boost_round=512,callbacks=[callback]);model.save_model(str(path))
        done.write_text(json.dumps(dict(rows=len(y),trees=model.num_trees(),seconds=time.perf_counter()-start),indent=2))
    event('dense_scored_training_complete')


def main():
    threadpool_limits(1)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,10,12,14,16,18) if v in p.cpu_affinity()])
    if (RUN/'dense_fit/complete.json').exists():
        plan=json.loads((RUN/'dense_fit/plan.json').read_text())
    else:
        FastEncoder().extract(np.zeros((1,112),np.float32),np.array([0],np.int64))
        folder=extract()
        plan=assemble(folder)
    train(plan)


if __name__=='__main__':main()
