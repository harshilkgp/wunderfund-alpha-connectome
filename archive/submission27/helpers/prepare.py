"""Generate full causal forecasts once; masks/labels never enter prediction."""
from core import *
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import threading,psutil,argparse


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    threadpool_limits(1)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    Parent=parent_class();warm=Parent()
    with np.load(ROOT/'runs/v23_shallow_residual/isolation_inputs.npz') as z:x=z['x'];expected=z['expected']
    reset(warm,x[0]);actual=rollout(x,warm.kernel)
    np.testing.assert_array_equal(actual[99:],expected[99:])
    (RUN/'rollout_parity.json').write_text(json.dumps(dict(rows=len(x),bit_exact=True,source='Frozen public23 isolated-stream reference')))
    folder=RUN/'forecasts';folder.mkdir(exist_ok=True)
    ids=list(range(1,1873,2)) if args.audit else list(range(2,1873,4))
    groups=[g for g in ids if not (folder/f'{g:05d}.npz').exists()]
    reader=Reader('valid');local=threading.local();start=time.perf_counter()
    def work(x):
        if not hasattr(local,'model'):local.model=Parent()
        reset(local.model,x[0]);return rollout(x,local.model.kernel)
    with ThreadPoolExecutor(max_workers=6) as pool:
        def submit(i):
            x,y,m=reader.read(groups[i]);return pool.submit(work,x),y,m
        tasks={i:submit(i) for i in range(min(12,len(groups)))}
        for i,g in enumerate(groups):
            future,y,m=tasks.pop(i);pred=future.result()
            if i+12<len(groups):tasks[i+12]=submit(i+12)
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,pred=pred,y=y,scored=m&(np.arange(20000)>=99));os.replace(tmp,path)
            if (i+1)%24==0 or i+1==len(groups):event('forecast_filter_full_streams',role='audit' if args.audit else 'selection',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    event('forecast_filter_stream_cache_complete',role='audit' if args.audit else 'selection',sequences=len(ids))


if __name__=='__main__':main()
