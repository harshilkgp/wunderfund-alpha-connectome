"""Full-sequence training throughput versus Torch thread count."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ['OPENBLAS_NUM_THREADS']='1'
import time,json,numpy as np,torch,psutil
from submission8.helpers.model import TemporalNet
torch.set_num_interop_threads(1);torch.set_flush_denormal(True);torch.manual_seed(82101)
records=[]
for threads in (1,2,4,8):
    torch.set_num_threads(threads);model=TemporalNet();opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    x=torch.randn(1,20000,344);y=torch.randn(1,20000,2).clamp(-2,2);times=[]
    for rep in range(4):
        start=time.perf_counter();p,_=model(x);loss=(y.abs()*(p-y).square()).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();times.append(time.perf_counter()-start)
    sec=float(np.median(times[1:]));record=dict(threads=threads,seconds=sec,rows_per_second=20000/sec,
        process_mb=psutil.Process().memory_info().rss/2**20)
    records.append(record);print(json.dumps(record),flush=True)
(ROOT/'runs/v8_tcn/thread_benchmark.json').write_text(json.dumps(records,indent=2))
