"""Benchmark the equivalent convolution formulation without other trainers."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch,time,json
from threadpoolctl import threadpool_limits
from submission8.helpers.data import RUN,Reader,features,normalizer,splits
from submission8.helpers.model import TemporalNet
torch.set_num_interop_threads(1);np.finfo(np.float32);np.finfo(np.float64);torch.set_flush_denormal(True)
reader=Reader('train');norm=normalizer();x,y,_=reader.read(splits()[0][0]);f=features(x,norm)
xt=torch.from_numpy(f[None]);yt=torch.from_numpy(y[None]);state=torch.load(RUN/'checkpoint.pt',map_location='cpu',weights_only=False)['model'];records=[]
for threads,blas in ((2,1),(4,1),(8,1),(2,2),(4,4),(8,8)):
    torch.set_num_threads(threads);threadpool_limits(blas,user_api='blas');model=TemporalNet();model.load_state_dict(state)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4);times=[]
    for rep in range(5):
        start=time.perf_counter();p=model(xt)[0];loss=(yt[:,99:].abs()*(p[:,99:]-yt[:,99:]).square()).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();times.append(time.perf_counter()-start)
    sec=float(np.median(times[1:]));record=dict(threads=threads,blas=blas,seconds=sec,rows_per_second=20000/sec)
    records.append(record);print(json.dumps(record),flush=True)
(RUN/'linear_threads.json').write_text(json.dumps(records,indent=2))
