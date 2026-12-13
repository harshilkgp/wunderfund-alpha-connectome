from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
import time,json,numpy as np,torch,psutil
from submission8.helpers.model import TemporalNet
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
torch.manual_seed(82101)
model=TemporalNet();opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
records=[]
for batch,steps in ((4,512),(4,1024),(2,2048),(1,20000)):
    x=torch.randn(batch,steps,344);y=torch.randn(batch,steps,2).clamp(-2,2);times=[]
    for rep in range(4):
        start=time.perf_counter();p,_=model(x);loss=(y.abs()*(p-y).square()).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();times.append(time.perf_counter()-start)
    sec=float(np.median(times[1:]));record=dict(batch=batch,chunk=steps,seconds=sec,
        rows_per_second=batch*steps/sec,estimated_one_fit_pass_hours=sec*9546*20000/(batch*steps)/3600,
        process_mb=psutil.Process().memory_info().rss/2**20)
    records.append(record);print(json.dumps(record),flush=True)
run=ROOT/'runs/v8_tcn';run.mkdir(parents=True,exist_ok=True)
(run/'throughput.json').write_text(json.dumps(dict(torch=torch.__version__,threads=4,parameters=sum(p.numel() for p in model.parameters()),benchmarks=records),indent=2))
