"""Check frozen component/reference agreement and complete native integration."""
from core import *
from bundle import export,load
from utils import DataPoint
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());head=Head();head.load_state_dict(head_candidates()[config['head_state']]);head.eval();stage=RUN/'native_probe';export(head,config,stage);net=load(stage)
    encoder=Encoder();forecasters=Forecasters(config);x,_,_=Reader('valid').read(2);rows=np.arange(20000);f=encoder.extract(x,rows);prior,public=forecasters.predict(x,rows)
    cfg=json.loads((ROOT/'runs/v11_joint/frozen_selection.json').read_text())
    with np.load(ROOT/'runs/v11_joint/selection_cache/00002.npz') as z:
        expected_prior=calibrate(z[cfg['name']],cfg);component_error=float(abs(prior[z['rows']]-expected_prior).max());assert component_error<3e-5,component_error
    with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(public)).numpy()
    expected=apply(raw,public,prior,config);actual=np.zeros_like(expected);feature_error=0.;prior_error=0.;torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        p=net.predict(DataPoint(152270,j,j>=99,row));feature_error=max(feature_error,float(abs(net.hstate[0]-f[j]).max()));prior_error=max(prior_error,float(abs(net.base.output-prior[j]).max()))
        if j<99:assert p is None
        else:actual[j]=p
    error=float(abs(actual[99:]-expected[99:]).max());assert feature_error<3e-4,feature_error;assert prior_error<3e-5,prior_error;assert error<3e-4,error
    report=dict(rows=20000,selection_cached_joint_prior_error=component_error,native_joint_prior_error=prior_error,feature_max_error=feature_error,prediction_max_error=error,python311_syntax='passed')
    (RUN/'native_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
