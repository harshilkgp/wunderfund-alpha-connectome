"""Check spectral FFT/recurrence/chunk causality and CPU training throughput."""
from pathlib import Path
import os,sys,time,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet,SpectralMemory,optimizer
from submission10.helpers.data import RUN,Reader,features,normalizer


def verify():
    torch.manual_seed(100101)
    memory=SpectralMemory(8,4);u=torch.randn(2,777,8)
    actual,final=memory(u)
    _,a,b,c=memory.discrete()
    state=torch.zeros(2,8,4,dtype=torch.cfloat);outputs=[]
    for row in u.unbind(1):
        state=state*a[None]+b[None]*row[:,:,None]
        outputs.append(2*(state*c[None]).real.sum(-1)+row*memory.direct)
    expected=torch.stack(outputs,1)
    error=float((expected-actual).abs().max())
    assert error<2e-5,error
    np.testing.assert_allclose(final.detach().numpy(),state.detach().numpy(),atol=2e-5,rtol=2e-5)
    p1,s=memory(u[:,:333]);p2,s=memory(u[:,333:],s)
    chunk_error=float((torch.cat((p1,p2),1)-actual).abs().max())
    assert chunk_error<2e-5,chunk_error
    net=SpectralNet(channels=16,modes=4,layers=3,dropout=0);net.eval()
    with torch.no_grad():net.head.weight.normal_(std=.1)
    x=torch.randn(1,900,568);changed=x.clone();changed[:,400:]=torch.randn_like(changed[:,400:])
    with torch.no_grad():p,_=net(x);q,_=net(changed)
    # FFT roundoff can depend on the padded suffix; it must be below useful
    # prediction precision, while the streaming recurrence is strictly causal.
    prefix_error=float((p[:,:400]-q[:,:400]).abs().max());assert prefix_error<2e-5,prefix_error
    with torch.no_grad():p1,s=net(x[:,:333]);p2,s=net(x[:,333:],s)
    net_chunk_error=float((p-torch.cat((p1,p2),1)).abs().max());assert net_chunk_error<2e-5,net_chunk_error
    result=dict(fft_recurrence_max_error=error,chunk_memory_error=chunk_error,
                future_suffix_prefix_error=prefix_error,net_chunk_error=net_chunk_error)
    print(json.dumps(result),flush=True);return result


def main():
    RUN.mkdir(exist_ok=True,parents=True);torch.set_num_interop_threads(1)
    torch.set_num_threads(1);torch.set_flush_denormal(True);threadpool_limits(limits=1)
    checked=verify()
    reader=Reader('train');x,y,_=reader.read(0);f=features(x,normalizer())
    results=[]
    for channels,modes,threads,batch,length in [(48,8,4,1,4096),(48,8,4,1,20000),(48,8,4,2,20000),(48,4,4,2,20000),(48,8,8,2,20000)]:
        torch.set_num_threads(threads);torch.manual_seed(100102)
        model=SpectralNet(channels=channels,modes=modes);opt=optimizer(model)
        xx=torch.from_numpy(np.tile(f[None,:length],(batch,1,1)))
        yy=torch.from_numpy(np.tile(y[None,:length],(batch,1,1)))
        times=[]
        for _ in range(3):
            start=time.perf_counter();pred,_=model(xx)
            loss=(yy[:,99:].abs()*(pred[:,99:]-yy[:,99:]).square()).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            times.append(time.perf_counter()-start)
        seconds=float(np.median(times[1:]));rows=batch*length
        record=dict(channels=channels,modes=modes,threads=threads,batch=batch,length=length,stride=model.stride,
                    seconds=seconds,rows_per_second=rows/seconds,
                    two_original_pass_hours=9546*20000*2/rows*seconds/3600)
        results.append(record);print(json.dumps(record),flush=True)
        del model,opt,xx,yy,pred,loss
    (RUN/'probe.json').write_text(json.dumps(dict(verification=checked,throughput=results),indent=2))


if __name__=='__main__':main()
