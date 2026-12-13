"""Compare full-precision recurrent implementations on identical full sequences."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from submission11.helpers.core import JointNet
from threadpoolctl import threadpool_limits
import psutil

threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
p=psutil.Process();allowed=p.cpu_affinity()
if 0 in allowed:p.cpu_affinity([0])
reader=Reader('train');xs=[reader.read(g)[0] for g in range(20,24)]
model=JointNet();model.eval();ort=Extractor().session;z=np.zeros((1,1,128),np.float32)
t=time.perf_counter();reference=ort.run(['h0','h1'],dict(x=xs[0][:,None],s0=z,s1=z));ort_s=time.perf_counter()-t
timing={};errors={}
for b in (1,4):
    xx=torch.from_numpy(np.stack(xs[:b]));zz=torch.zeros(1,b,128)
    t=time.perf_counter()
    with torch.no_grad():
        h0,_=model.lower(xx,zz);h1,_=model.backbone.upper(h0,zz)
    timing[str(b)]=time.perf_counter()-t
    error=max(float(abs(h.numpy()[0]-r[:,0,0]).max()) for h,r in zip((h0,h1),reference))
    errors[str(b)]=error
    print(json.dumps(dict(batch=b,seconds=timing[str(b)],max_error=error)),flush=True)
    # This is a training-cache alternative. Its error must stay below the
    # existing3e-4 feature parity bound; deployment remains the original GRU.
    assert error<3e-4,error
d=dict(ort_single_seconds=ort_s,torch_batch_seconds=timing,max_state_errors=errors,passed=True)
(RUN/'torch_rollout_probe.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
