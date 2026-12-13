"""Complete original-fit sequence coverage, small half-precision feature cache."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import *
import argparse
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from submission21.helpers.fast_features import FastEncoder
import threading


def plan():
    path = RUN / 'cache_plan.json'
    fit, holdout = splits()
    groups = [('train', int(g), 128, 'fit') for g in sorted(fit)]
    groups += [('valid', g, 512, 'fit') for g in range(0, 1873, 4)]
    # This head and its input encoder have never fitted the original holdout.
    groups += [('train', int(g), 256, 'holdout') for g in sorted(holdout)]
    offset = 0
    records = []
    for source, group, count, role in groups:
        records.append(dict(source=source, group=group, count=count, role=role,
                            offset=offset))
        offset += count
    d = dict(records=records, rows=offset,
             fit_rows=sum(r['count'] for r in records if r['role'] == 'fit'),
             original_fit_rows=len(fit)*128, valid_fit_rows=469*512,
             original_fit_sequences=len(fit), original_holdout_sequences=len(holdout),
             features=DIM, storage='float16 features; float32 targets',
             encoder_sha256=hashlib.sha256((ROOT/'runs/v10_spectral/epoch_2.pt').read_bytes()).hexdigest(),
             selection_validation_groups=list(range(2,1873,4)),
             audit_validation_groups=list(range(1,1873,2)),
             row_rule='Seeded uniform without replacement, causal full-sequence encoder',
             seed=210231, version=1)
    digest = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    d['fingerprint'] = digest
    if path.exists():
        assert json.loads(path.read_text()) == d
    else:
        path.write_text(json.dumps(d, indent=2))
    return d


def main(args):
    threadpool_limits(limits=1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    p = plan()
    folder = RUN/'train_cache'
    folder.mkdir(exist_ok=True)
    shapes = dict(x=((p['rows'], DIM), np.float16),
                  y=((p['rows'], 2), np.float32),
                  scored=((p['rows'],), np.bool_))
    arrays = {}
    for name, (shape, dtype) in shapes.items():
        path = folder/f'{name}.npy'
        arrays[name] = (np.load(path, mmap_mode='r+') if path.exists() else
                       np.lib.format.open_memmap(path, mode='w+', shape=shape, dtype=dtype))
        assert arrays[name].shape == shape and arrays[name].dtype == dtype
    cp = RUN/'cache_progress.npz'
    done=0; total=np.zeros(DIM); square=np.zeros(DIM); count=0
    if cp.exists():
        with np.load(cp) as z:
            assert str(z['fingerprint'].item()) == p['fingerprint']
            done=int(z['completed']);total=z['sum'];square=z['square'];count=int(z['count'])
    if done == len(p['records']):
        event('quadratic_cache_already_complete', groups=done);return
    # Sparse streaming extraction is checked against the independent FFT/Torch
    # reference. Four bounded workers avoid full 20k activation tensors.
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity()
    cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:process.cpu_affinity(cores)
    local=threading.local();start=time.perf_counter();first=done
    def load(item):
        torch.set_flush_denormal(True)
        if not hasattr(local,'readers'):
            local.readers={};local.encoder=FastEncoder()
        if item['source'] not in local.readers:local.readers[item['source']]=Reader(item['source'])
        x,y,mask=local.readers[item['source']].read(item['group'])
        seed=p['seed']+item['group']+(1_000_000 if item['source']=='valid' else 0)
        rows=np.sort(np.random.default_rng(seed).choice(np.arange(99,20000),item['count'],replace=False))
        return local.encoder.extract(x,rows),y[rows],mask[rows]
    stop=min(len(p['records']),done+args.max_new) if args.max_new else len(p['records'])
    # Compile once before starting independent native workers.
    warm=FastEncoder();warm.extract(np.zeros((1,112),np.float32),np.asarray([0],np.int64))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={i:pool.submit(load,p['records'][i]) for i in range(done,min(stop,done+8))}
        for i in range(done,stop):
            f,y,mask=futures.pop(i).result();item=p['records'][i]
            if i+8<stop:futures[i+8]=pool.submit(load,p['records'][i+8])
            a=item['offset'];b=a+item['count']
            # Half precision is training-cache compression, not an online transform.
            q=f.astype(np.float16)
            arrays['x'][a:b]=q;arrays['y'][a:b]=y;arrays['scored'][a:b]=mask
            if item['source']=='train' and item['role']=='fit':
                z=q.astype(np.float64);total+=z.sum(0);square+=(z*z).sum(0);count+=len(z)
            if (i+1)%32==0 or i+1==stop:
                for v in arrays.values():v.flush()
                tmp=cp.with_suffix('.tmp.npz')
                np.savez(tmp, fingerprint=np.asarray(p['fingerprint']),completed=np.asarray(i+1),
                         sum=total,square=square,count=np.asarray(count))
                os.replace(tmp,cp)
                elapsed=time.perf_counter()-start
                event('quadratic_broad_features',groups=i+1,total=len(p['records']),
                      cached_rows=b,seconds=round(elapsed,1),
                      remaining_minutes=round(elapsed/max(i+1-first,1)*(len(p['records'])-i-1)/60,1))
                for v in arrays.values():v._mmap.close()
                arrays={name:np.load(folder/f'{name}.npy',mmap_mode='r+') for name in shapes}
    if stop==len(p['records']):
        mean=total/count;std=np.sqrt(np.maximum(square/count-mean*mean,.25**2))
        np.savez(RUN/'normalizer.npz',mean=mean.astype(np.float32),std=std.astype(np.float32),count=np.asarray(count))
        (RUN/'cache_complete.json').write_text(json.dumps(dict(rows=p['rows'],groups=stop,fingerprint=p['fingerprint']),indent=2))
        event('quadratic_broad_cache_complete',rows=p['rows'],groups=stop)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--max-new',type=int,default=0)
    main(parser.parse_args())
