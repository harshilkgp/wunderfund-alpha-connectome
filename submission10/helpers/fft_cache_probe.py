"""Prove frozen-kernel reuse is exact and invalidates after parameter changes."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import torch,numpy as np,time,json
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet
from submission10.helpers.data import RUN


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);torch.manual_seed(100701)
    state=torch.load(RUN/'epoch_2.pt',map_location='cpu',weights_only=False);net=SpectralNet(**state['config']);net.load_state_dict(state['ema']);net.eval()
    x=torch.randn(1,20000,state['config']['features']);times={}
    def mode(enabled):
        for b in net.blocks:b.memory._eval_cache_enabled=enabled
    with torch.no_grad():
        mode(False);start=time.perf_counter();reference=net(x,return_states=False)[0];times['uncached_seconds']=time.perf_counter()-start
        mode(True);cold=net(x,return_states=False)[0]
        start=time.perf_counter();warm=net(x,return_states=False)[0];times['cached_seconds']=time.perf_counter()-start
        torch.testing.assert_close(cold,reference,atol=0,rtol=0);torch.testing.assert_close(warm,reference,atol=0,rtol=0)
        net.blocks[0].memory.coefficient[0,0,0].add_(.01)
        refreshed=net(x,return_states=False)[0];mode(False);expected=net(x,return_states=False)[0]
        torch.testing.assert_close(refreshed,expected,atol=0,rtol=0)
    report=dict(rows=20000,cold_and_warm_predictions='bit exact',parameter_version_invalidation='bit exact',**times,
      speedup=times['uncached_seconds']/times['cached_seconds'],scope='Offline frozen Torch evaluation only; training and exported streaming mathematics unchanged')
    (RUN/'fft_cache_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
