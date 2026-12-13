"""Check inherited fast activations on fixed public26 weights and fitting data."""
from pathlib import Path
import sys,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission35.helpers.core import *
from submission35.helpers.activations import optimize
from submission28.helpers.prepare import Frozen
from submission28.helpers.bundle import load
from submission28.helpers.core import Reader
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import psutil


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([0 if 0 in p.cpu_affinity() else p.cpu_affinity()[0]])
    stage=RUN/'activation_probe';stage.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/'submission26.zip') as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name))
    optimize(stage);native=load(stage,'fast_probe35');x,y,m=Reader('train').read(18);rows=np.arange(20000)
    expected=Frozen().extract(x,y,m,rows,'valid')['teacher'];actual=np.zeros_like(expected);torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        pred=native.predict(SimpleNamespace(seq_ix=350701,step_in_seq=j,need_prediction=j>=99,state=row))
        if j>=99:actual[j]=pred
    error=abs(actual[99:]-expected[99:]);keep=m&(rows>=99);impact=score(moments(y[keep],actual[keep]))-score(moments(y[keep],expected[keep]))
    assert np.isfinite(actual).all();assert np.any(error>3e-4,axis=1).mean()<.005,float(error.max());assert abs(impact).max()<2e-5,impact
    report=dict(source='train',group=18,rows=20000,max_error=float(error.max()),quantile999_error=float(np.quantile(error,.999)),target_metric_delta=impact.tolist(),
        status='Accuracy diagnostic only; final candidate requires independent80k rows and serial timing',public26_weights_unchanged=True)
    (RUN/'activation_probe.json').write_text(json.dumps(report,indent=2));event('full64_activation_probe',**report)


if __name__=='__main__':main()
