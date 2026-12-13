"""One frozen spectral rollout per fit sequence; current568 and held latent96."""
from core import *
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    parent=json.loads((OLD/'cache_plan.json').read_text());items=parent['records'];n=parent['rows']//2;folder=RUN/'train_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256(ENCODER.read_bytes()+parent['fingerprint'].encode()+b'fast-current568-held96-halfrows-v1').hexdigest()
    (RUN/'plan.json').write_text(json.dumps(dict(rows=n,features=DIM,groups=len(items),original_groups=640,validfit_groups=469,
      row_rule='Every2nd sorted seeded sample of fixed latent12plan; original256/validfit1024rows per sequence',
      encoder='Fixed original-pass2EMA spectral96channel stride8; no new encoder training',encoder_sha256=hashlib.sha256(ENCODER.read_bytes()).hexdigest(),fingerprint=digest),indent=2))
    path=folder/'x.npy';progress=RUN/'cache_progress.npz';done=0;total=np.zeros(DIM);square=np.zeros(DIM);count=0
    if progress.exists():
        with np.load(progress) as z:
            assert str(z['fingerprint'].item())==digest;done=int(z['completed']);total=z['sum'];square=z['square'];count=int(z['norm_count'])
    if done==len(items):event('fast_head_cache_already_complete',groups=done,rows=n);return
    if not path.exists():
        a=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,DIM));a.flush();a._mmap.close()
    a=np.lib.format.open_memmap(path,mode='r+');ycache=np.load(OLD/'train_cache/y.npy',mmap_mode='r');encoder=Encoder();readers={};start=time.perf_counter()
    def prepare(item):
        torch.set_flush_denormal(True);source=item['source'];g=item['group']
        if source=='valid':assert g%4==0
        if source not in readers:readers[source]=Reader(source)
        x,y,_=readers[source].read(g);seed=120203+g+(1_000_000 if source=='valid' else 0)
        rows=np.sort(np.random.default_rng(seed).choice(np.arange(99,20000),item['count'],replace=False))[::2]
        np.testing.assert_array_equal(y[rows],ycache[item['offset']:item['offset']+item['count']:2]);return x,rows
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,items[done])
        for i in range(done,len(items)):
            x,rows=future.result()
            if i+1<len(items):future=pool.submit(prepare,items[i+1])
            ff=encoder.extract(x,rows);item=items[i];begin=item['offset']//2;a[begin:begin+len(ff)]=ff
            if item['source']=='train':
                q=ff.astype(np.float64);total+=q.sum(0);square+=(q*q).sum(0);count+=len(ff)
            if (i+1)%16==0 or i+1==len(items):
                a.flush();a._mmap.close();a=np.lib.format.open_memmap(path,mode='r+')
                tmp=progress.with_suffix('.tmp.npz');np.savez(tmp,fingerprint=np.asarray(digest),completed=np.asarray(i+1),sum=total,square=square,norm_count=np.asarray(count));os.replace(tmp,progress)
                event('fast_head_training_features',groups=i+1,total=len(items),rows=begin+len(ff),seconds=round(time.perf_counter()-start,1))
    mean=total/count;std=np.sqrt(np.maximum(square/count-mean*mean,.25**2))
    np.savez(RUN/'normalizer.npz',mean=mean.astype(np.float32),std=std.astype(np.float32),normalization_rows=np.asarray(count),source=np.asarray('Only640originalfit groups; no selection/audit inputs or labels'))
    a.flush();a._mmap.close();(RUN/'cache_complete.json').write_text(json.dumps(dict(groups=len(items),rows=n,fingerprint=digest),indent=2));event('fast_head_cache_complete',rows=n)


if __name__=='__main__':main()
