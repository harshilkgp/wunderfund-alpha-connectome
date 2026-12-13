"""Add full-context GRU states and exact-parent forecasts to broad fit rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import argparse,threading,shutil,psutil


def main(args):
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();allowed=p.cpu_affinity();requested=(0,2,4,6,8,10,12,14)
    cores=[v for v in requested if v in allowed]
    if len(cores)==len(requested):p.cpu_affinity(cores)
    plan=json.loads((DATA/'cache_plan.json').read_text());shutil.copy2(DATA/'cache_plan.json',RUN/'cache_plan.json')
    n=plan['rows'];folder=RUN/'train_cache';folder.mkdir(exist_ok=True)
    specs=dict(hidden=((n,256),np.float16),base=((n,2),np.float32))
    arrays={}
    for name,(shape,dtype) in specs.items():
        path=folder/f'{name}.npy'
        arrays[name]=np.load(path,mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
        assert arrays[name].shape==shape and arrays[name].dtype==dtype
    progress=RUN/'cache_progress.npz';done=0;total=np.zeros(258);square=np.zeros(258);count=0
    fingerprint=hashlib.sha256((DATA/'cache_plan.json').read_bytes()+(ROOT/'submission14.zip').read_bytes()+b'broad-public14-hidden256-residual-v1').hexdigest()
    if progress.exists():
        with np.load(progress) as z:
            assert str(z['fingerprint'].item())==fingerprint
            done=int(z['completed']);total=z['sum'];square=z['square'];count=int(z['count'])
    event('broad_state_cache_resuming',groups=done,total=len(plan['records']))
    def finalize():
        mean=total/count;floor=np.r_[np.full(256,.05),np.full(2,.1)]
        std=np.sqrt(np.maximum(square/count-mean*mean,floor**2))
        with np.load(DATA/'normalizer.npz') as z:
            mean=np.r_[z['mean'],mean];std=np.r_[z['std'],std]
        np.savez(RUN/'normalizer.npz',mean=mean.astype(np.float32),std=std.astype(np.float32),rows=np.asarray(count))
        (RUN/'cache_complete.json').write_text(json.dumps(dict(groups=len(plan['records']),rows=n,fingerprint=fingerprint),indent=2))
        event('broad_state_cache_complete',groups=len(plan['records']),rows=n)
    if done==len(plan['records']):
        finalize();return
    stop=min(len(plan['records']),done+args.max_new) if args.max_new else len(plan['records'])
    local=threading.local();readers={};head=old_head();qmap=np.load(DATA/'train_cache/x.npy',mmap_mode='r');ymap=np.load(DATA/'train_cache/y.npy',mmap_mode='r')
    start=time.perf_counter();first=done
    def prepare(item,x,y):
        torch.set_flush_denormal(True)
        if not hasattr(local,'extractor'):local.extractor=Extractor()
        source=item['source'];g=item['group']
        seed=plan['seed']+g+(1_000_000 if source=='valid' else 0)
        rows=np.sort(np.random.default_rng(seed).choice(np.arange(99,20000),item['count'],replace=False))
        latent,base9=local.extractor.extract(x,rows)
        return latent[:,:256].copy(),base9,y[rows]
    with ThreadPoolExecutor(max_workers=8) as pool:
        def submit(i):
            item=plan['records'][i];source=item['source']
            # Parquet metadata for10,607groups is large. A single input reader
            # feeds bounded CPU tasks instead of replicating metadata per worker.
            if source not in readers:readers[source]=Reader(source)
            x,y,_=readers[source].read(item['group'])
            return pool.submit(prepare,item,x,y)
        tasks={i:submit(i) for i in range(done,min(stop,done+16))}
        for i in range(done,stop):
            hidden,base9,y=tasks.pop(i).result();item=plan['records'][i]
            if i+16<stop:tasks[i+16]=submit(i+16)
            a=item['offset'];b=a+item['count'];np.testing.assert_array_equal(y,ymap[a:b])
            f=np.array(qmap[a:b],np.float32)
            with torch.no_grad():base=apply14(head(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
            hh=hidden.astype(np.float16);arrays['hidden'][a:b]=hh;arrays['base'][a:b]=base
            if item['source']=='train' and item['role']=='fit':
                z=np.column_stack((hh,base)).astype(np.float64);total+=z.sum(0);square+=(z*z).sum(0);count+=len(z)
            if (i+1)%32==0 or i+1==stop:
                for v in arrays.values():v.flush()
                tmp=progress.with_suffix('.tmp.npz');np.savez(tmp,fingerprint=np.asarray(fingerprint),completed=np.asarray(i+1),sum=total,square=square,count=np.asarray(count));atomic_replace(tmp,progress)
                elapsed=time.perf_counter()-start
                event('broad_state_features',groups=i+1,total=len(plan['records']),seconds=round(elapsed,1),remaining_minutes=round(elapsed/max(i+1-first,1)*(len(plan['records'])-i-1)/60,1))
                for v in arrays.values():v._mmap.close()
                arrays={name:np.load(folder/f'{name}.npy',mmap_mode='r+') for name in specs}
    if stop==len(plan['records']):
        finalize()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--max-new',type=int,default=0);main(p.parse_args())
