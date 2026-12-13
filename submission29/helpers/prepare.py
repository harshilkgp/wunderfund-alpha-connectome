"""Cache the frozen first five CNN blocks; reuse all other fitting inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission29.helpers.core import *
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import psutil,threading,argparse


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--max-new',type=int,default=0);args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    plan=json.loads((BASE/'cache_plan.json').read_text());records=[r for r in plan['records'] if not (CACHE/f"{r['source']}_{r['group']:05d}.npz").exists()]
    if args.max_new:records=records[:args.max_new]
    readers={};local=threading.local();start=time.perf_counter()
    def work(x,rows):
        torch.set_flush_denormal(True)
        if not hasattr(local,'frozen'):local.frozen=FrozenCNN()
        return local.frozen.extract(x,rows)
    with ThreadPoolExecutor(max_workers=3) as pool:
        def submit(i):
            r=records[i]
            if r['source'] not in readers:readers[r['source']]=Reader(r['source'])
            x,_,_=readers[r['source']].read(r['group'])
            with np.load(BASE/'fit_sequences'/f"{r['source']}_{r['group']:05d}.npz") as z:rows=z['rows']
            return pool.submit(work,x,rows)
        tasks={i:submit(i) for i in range(min(6,len(records)))}
        for i,r in enumerate(records):
            d=tasks.pop(i).result()
            if i+6<len(records):tasks[i+6]=submit(i+6)
            path=CACHE/f"{r['source']}_{r['group']:05d}.npz";tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,**d);atomic_replace(tmp,path)
            if (i+1)%64==0 or i+1==len(records):event('cnn_adapt_fit_cache',groups=i+1,total=len(records),seconds=round(time.perf_counter()-start,1))
    complete=all((CACHE/f"{r['source']}_{r['group']:05d}.npz").exists() for r in plan['records'])
    if complete:(RUN/'cache_complete.json').write_text(json.dumps(dict(sequences=len(plan['records']),complete=True)))
    event('cnn_adapt_cache_finished',complete=complete,new_sequences=len(records))


if __name__=='__main__':main()
