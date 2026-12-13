"""Prepare fixed selection inputs while fitting continues on separate cores."""
from core import *
from submission28.helpers.evaluate import stream
from threadpoolctl import threadpool_limits
import psutil


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,10) if v in p.cpu_affinity()])
    folder=RUN/'valid_inputs';folder.mkdir(exist_ok=True)
    groups=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()]
    start=time.perf_counter()
    for i,(g,d) in enumerate(stream(groups)):
        path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**d);atomic_replace(tmp,path)
        if (i+1)%32==0 or i+1==len(groups):event('memory_adapt_fixed_selection_inputs',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))


if __name__=='__main__':main()
