"""Verify causal feature optimization and measure full20k training throughput."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import time,json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet,optimizer
from submission10.helpers.data import RUN,Reader,features,features_reference,normalizer


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);threadpool_limits(limits=1,user_api='blas');torch.set_flush_denormal(True)
    reader=Reader('valid');x,y,_=reader.read(0);norm=normalizer()
    start=time.perf_counter();reference=features_reference(x,norm);reference_time=time.perf_counter()-start
    compiled=features(x,norm);error=float(abs(compiled-reference).max());assert error<5e-5,error
    np.testing.assert_array_equal(compiled[:769],features(x[:769],norm))
    ft=[]
    for _ in range(3):
        start=time.perf_counter();features(x,norm);ft.append(time.perf_counter()-start)
    print(json.dumps(dict(feature_error=error,reference_seconds=reference_time,compiled_seconds=float(np.median(ft)))),flush=True)
    results=[]
    for threads in (1,2,4):
        torch.set_num_threads(threads);torch.manual_seed(100314);model=SpectralNet();opt=optimizer(model)
        xx=torch.from_numpy(np.stack((compiled,compiled)));yy=torch.from_numpy(np.stack((y,y)));times=[]
        for _ in range(3):
            start=time.perf_counter();pred,_=model(xx,return_states=False)
            loss=(yy[:,99:].abs()*(pred[:,99:]-yy[:,99:]).square()).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            times.append(time.perf_counter()-start)
        seconds=float(np.median(times[1:]));record=dict(torch_threads=torch.get_num_threads(),batch=2,rows=40000,seconds=seconds,
          two_original_pass_compute_hours=9546*seconds/3600)
        print(json.dumps(record),flush=True);results.append(record);del model,opt,xx,yy,pred,loss
    report=dict(feature_max_error=error,causal_prefix='bit exact',reference_feature_seconds=reference_time,
      compiled_feature_seconds=float(np.median(ft)),training=results,scope='Prototype throughput under concurrent independent training and joint selection; not validation score')
    (RUN/'throughput_optimized.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
