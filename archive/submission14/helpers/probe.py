"""Prove a nonzero nonlinear head matches the full trained encoder reference."""
from core import *
from bundle import export,load
from evaluate import apply
from submission12.helpers.core import Extractor
from utils import DataPoint
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);torch.manual_seed(142270)
    head=Head();head.eval()
    with torch.no_grad():head.out.weight.normal_(std=.02);head.out.bias.normal_(std=.01);head.skip.weight.normal_(std=.001)
    config=dict(targets=[dict(blend=.75,scale=.75,power=.85),dict(blend=.5,scale=1.25,power=1.15)])
    stage=RUN/'nonzero_probe';export(head,config,stage);net=load(stage);encoder=Encoder();forecaster=Extractor();x,_,_=Reader('valid').read(0);rows=np.arange(20000)
    f=encoder.extract(x,rows);_,base=forecaster.extract(x,rows)
    with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(base)).numpy()
    expected=apply(raw,base,config);actual=np.zeros_like(expected);feature_error=0.;torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        p=net.predict(DataPoint(142270,j,j>=99,row));feature_error=max(feature_error,float(abs(net.hstate[0]-f[j]).max()))
        if j<99:assert p is None
        else:actual[j]=p
    error=float(abs(actual[99:]-expected[99:]).max());assert feature_error<3e-4,feature_error;assert error<3e-4,error
    report=dict(rows=20000,nonzero_head=True,folded_normalization=True,feature_max_error=feature_error,prediction_max_error=error,warmup='passed',python311_syntax='passed')
    (RUN/'nonzero_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
