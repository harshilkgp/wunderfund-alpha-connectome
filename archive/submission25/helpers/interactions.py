"""Explicit cross-instrument and permutation-invariant book interactions."""
from core import *
from numba import njit
from threadpoolctl import threadpool_limits
import psutil
import gc

EXTRA=160


@njit(nogil=True)
def augment(q):
    out=np.empty((len(q),DIM+EXTRA),np.float32)
    out[:,:DIM]=q
    for i in range(len(q)):
        pos=DIM
        for j in range(52):
            diff=q[i,96+j]-q[i,148+j]
            out[i,pos]=diff
            out[i,pos+52]=abs(diff)
            pos+=1
        pos=DIM+104
        for offset in (96,148):
            means=np.empty(6,np.float64)
            for group in range(6):
                first=offset+(11*group if group<4 else 44+4*(group-4))
                count=11 if group<4 else 4
                total=0.
                low=1e30
                high=-1e30
                for j in range(count):
                    v=q[i,first+j]
                    total+=v
                    low=min(low,v)
                    high=max(high,v)
                mean=total/count
                var=0.
                for j in range(count):var+=(q[i,first+j]-mean)**2
                means[group]=mean
                for v in (mean,np.sqrt(var/count),low,high):
                    out[i,pos]=np.rint(v*128)/128
                    pos+=1
            for v in (means[0]-means[1],means[2]-means[3],
                      means[4]-means[5],(means[0]-means[1])*(means[2]-means[3])):
                out[i,pos]=np.rint(v*128)/128
                pos+=1
        assert pos==DIM+EXTRA
    return out


class Features(lgb.Sequence):
    batch_size=2048
    def __init__(self,indices):
        self.indices=indices
        self.mean,self.std,self.coef=fixed()
        self.calls=0
        self.open()
    def open(self):
        self.q=np.load(DATA/'train_cache/x.npy',mmap_mode='r')
        self.h=np.load(OLD/'train_cache/hidden.npy',mmap_mode='r')
        self.base=np.load(OLD/'train_cache/base.npy',mmap_mode='r')
    def close(self):
        for a in (self.q,self.h,self.base):a._mmap.close()
    def __len__(self):return len(self.indices)
    def __getitem__(self,key):
        ix=np.atleast_1d(self.indices[key])
        f=pack(np.array(self.q[ix],np.float32),np.array(self.h[ix],np.float32),np.array(self.base[ix],np.float32))
        q=quantize(np.clip((f-self.mean)/self.std,-8,8))
        value=augment(q)
        self.calls+=1
        if self.calls%32==0:self.close();self.open()
        return value[0].astype(np.float64) if np.ndim(self.indices[key])==0 else value


def main():
    threadpool_limits(1)
    proc=psutil.Process()
    proc.cpu_affinity([v for v in (0,10,12,14) if v in proc.cpu_affinity()])
    indices=np.load(ROOT/'runs/v23_shallow_residual/fit_indices.npy')
    params=json.loads((RUN/'domain_objective.json').read_text())['params']
    params['num_threads']=3
    params['seed']=250242
    binary=RUN/'interactions.bin'
    source=Features(indices)
    # Warm this signature before the library requests individual samples.
    augment(np.zeros((1,DIM),np.float32))
    if not binary.exists():
        event('interaction_forest_binning',rows=len(indices),features=DIM+EXTRA)
        ds=lgb.Dataset(source,label=np.zeros(len(indices)),params=params,free_raw_data=True)
        ds.construct()
        ds.save_binary(str(binary))
        del ds
        gc.collect()
    source.close()
    y=np.array(np.load(DATA/'train_cache/y.npy',mmap_mode='r')[indices],np.float64)
    base=np.array(np.load(OLD/'train_cache/base.npy',mmap_mode='r')[indices],np.float64)
    weights=np.array(np.load(DATA/'focused_weights.npy',mmap_mode='r')[indices],np.float64)
    plan=json.loads((OLD/'cache_plan.json').read_text())
    weights[indices<plan['original_fit_rows']]*=.25
    objective=json.loads((RUN/'domain_objective.json').read_text())
    beta=np.asarray(objective['beta'])
    bias=np.asarray(objective['bias'])
    linear=np.empty_like(base)
    for a in range(0,len(indices),4096):
        b=min(a+4096,len(indices))
        f=packed_cache(indices[a:b])
        z=np.clip((f-source.mean)/source.std,-8,8)
        linear[a:b]=(z@source.coef[:,:DIM].T+source.coef[:,DIM]).astype(np.float32)
    active=(abs(base)<2).astype(np.float64)
    target=active/(active+.02)*(y*beta+bias-base)-linear
    w=weights[:,None]*abs(y)*(active+.02)
    ds=lgb.Dataset(str(binary),params=params,free_raw_data=True)
    ds.construct()
    for k in (0,1):
        done=RUN/f'interactions_target{k}_complete.json'
        if done.exists():continue
        ds.set_label(target[:,k])
        ds.set_weight(w[:,k])
        ds.set_init_score(np.zeros(len(indices)))
        path=RUN/f'interactions_target{k}.txt'
        start=time.perf_counter()
        def callback(env):
            if (env.iteration+1)%64==0:
                env.model.save_model(str(path))
                event('interaction_forest_training',target=k,trees=env.iteration+1,total=512,
                      seconds=round(time.perf_counter()-start,1))
        callback.order=20
        model=lgb.train(params,ds,num_boost_round=512,callbacks=[callback])
        model.save_model(str(path))
        done.write_text(json.dumps(dict(rows=len(indices),trees=model.num_trees(),
                                        features=DIM+EXTRA,seconds=time.perf_counter()-start),indent=2))
    event('interaction_forest_training_complete')


if __name__=='__main__':main()
