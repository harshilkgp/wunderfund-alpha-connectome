"""Cache complete causal backbone rollouts; sample only disjoint fit labels."""
from core import *
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    RUN.mkdir(exist_ok=True,parents=True);folder=RUN/'train_cache';folder.mkdir(exist_ok=True)
    old=json.loads((ROOT/'runs/v9_recurrent/cache_plan.json').read_text());records=[];offset=0
    for item in old['records']:
        n=512 if item['source']=='train' else 2048
        records.append(dict(source=item['source'],group=item['group'],offset=offset,count=n));offset+=n
    plan=dict(records=records,rows=offset,features=DIM,seed=120203,
      sampling='Seeded uniform rows after99 without replacement; original512rows/group,validfit2048rows/group',
      input_rule='Full20k causal frozen public9 backbones from zero state; all features at or before each sample; no teacher resets')
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()+b''.join((BASE/n).read_bytes() for n in ('legacy_weights.npz','network_weights.npz','stack.npz'))).hexdigest()
    plan['fingerprint']=fingerprint;(RUN/'cache_plan.json').write_text(json.dumps(plan,indent=2))
    definitions=dict(x=((offset,DIM),np.float32),y=((offset,2),np.float32),base=((offset,2),np.float32),weight=((offset,),np.float32))
    for name,(shape,dtype) in definitions.items():
        path=folder/f'{name}.npy'
        if not path.exists():
            a=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape);a.flush();a._mmap.close()
    progress=folder/'progress.npz';completed=0;total=np.zeros(DIM);square=np.zeros(DIM);norm_count=0;denom=np.zeros(2);row_count=0
    if progress.exists():
        with np.load(progress) as z:
            assert str(z['fingerprint'].item())==fingerprint;completed=int(z['completed']);total=z['sum'];square=z['square']
            norm_count=int(z['norm_count']);denom=z['denominator_sum'];row_count=int(z['row_count'])
    if completed==len(records):
        mean=total/norm_count;std=np.sqrt(np.maximum(square/norm_count-mean*mean,.0025))
        np.savez(RUN/'normalizer.npz',mean=mean.astype(np.float32),std=std.astype(np.float32),denominator=np.maximum(denom/row_count,1e-5).astype(np.float32),
          normalization_rows=np.asarray(norm_count),source=np.asarray('Only640originalfit groups,512sampled causal rows/group'))
        event('latent_cache_already_complete',groups=completed,rows=offset);return
    engine=Extractor();readers={};maps={name:np.lib.format.open_memmap(folder/f'{name}.npy',mode='r+') for name in definitions};start=time.perf_counter()
    def prepare(item):
        torch.set_flush_denormal(True);source=item['source']
        if source not in readers:readers[source]=Reader(source)
        x,y,m=readers[source].read(item['group'])
        seed=120203+item['group']+(1_000_000 if source=='valid' else 0)
        rows=np.random.default_rng(seed).choice(np.arange(99,20000),item['count'],replace=False);rows.sort()
        return x,y[rows],m[rows],rows
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,records[completed])
        for pos in range(completed,len(records)):
            item=records[pos];x,y,mask,rows=future.result()
            if pos+1<len(records):future=pool.submit(prepare,records[pos+1])
            f,base=engine.extract(x,rows);weight=np.full(len(rows),.2,np.float32) if item['source']=='train' else (.1+.9*mask).astype(np.float32)
            a=item['offset'];b=a+len(rows);maps['x'][a:b]=f;maps['y'][a:b]=y;maps['base'][a:b]=base;maps['weight'][a:b]=weight
            if item['source']=='train':
                ff=f.astype(np.float64);total+=ff.sum(0);square+=(ff*ff).sum(0);norm_count+=len(f)
            yy=y.astype(np.float64);denom+=(weight[:,None]*abs(yy)*yy*yy).sum(0);row_count+=len(y)
            if (pos+1)%16==0 or pos+1==len(records):
                for a in maps.values():a.flush();a._mmap.close()
                tmp=progress.with_suffix('.tmp.npz');np.savez(tmp,fingerprint=np.asarray(fingerprint),completed=np.asarray(pos+1),sum=total,square=square,
                  norm_count=np.asarray(norm_count),denominator_sum=denom,row_count=np.asarray(row_count));os.replace(tmp,progress)
                elapsed=time.perf_counter()-start;event('latent_cache',groups=pos+1,total_groups=len(records),rows=b,total_rows=offset,
                  seconds=round(elapsed,1),remaining_minutes=round(elapsed/(pos-completed+1)*(len(records)-pos-1)/60,1))
                maps={name:np.lib.format.open_memmap(folder/f'{name}.npy',mode='r+') for name in definitions}
    for a in maps.values():a._mmap.close()
    mean=total/norm_count;std=np.sqrt(np.maximum(square/norm_count-mean*mean,.0025))
    np.savez(RUN/'normalizer.npz',mean=mean.astype(np.float32),std=std.astype(np.float32),
      denominator=np.maximum(denom/row_count,1e-5).astype(np.float32),normalization_rows=np.asarray(norm_count),
      source=np.asarray('Only640originalfit groups,512sampled causal rows/group; no validation/audit normalization statistics'))
    event('latent_cache_complete',groups=len(records),rows=offset)


if __name__=='__main__':main()
