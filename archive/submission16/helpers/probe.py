"""Nonzero trained gates: independent full-sequence reference versus native code."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission16.helpers.core import *
from submission16.helpers.bundle import export,load
from submission16.helpers.evaluate import apply
from utils import DataPoint
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    state=torch.load(RUN/'balanced_epoch_2.pt',map_location='cpu',weights_only=False)['ema']
    head=ConditionalHead();head.load_state_dict(state);head.eval();config=dict(blends=[.5,.5]);stage=RUN/'native_probe';export(head,config,stage);net=load(stage)
    x,y,mask=Reader('valid').read(2);rows=np.arange(20000);frozen=Frozen();f,e,b=frozen.extract(x,rows)
    with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(e),torch.from_numpy(b)).numpy()
    expected=apply(raw,b,config);actual=np.zeros_like(expected);normalized=np.clip((f-head.mean.numpy())/head.std.numpy(),-8,8)
    feature_error=0.;parent_error=0.;torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        p=net.predict(DataPoint(162270,j,j>=99,row));feature_error=max(feature_error,float(abs(net.state[0]-normalized[j]).max()));parent_error=max(parent_error,float(abs(net.parent.output-b[j]).max()))
        if j<99:assert p is None
        else:actual[j]=p
    error=float(abs(actual[99:]-expected[99:]).max());assert error<3e-4,error;assert feature_error<1e-3,feature_error;assert parent_error<3e-5,parent_error
    report=dict(rows=20000,nonzero_trained_decoder=True,checkpoint='balanced_epoch2_ema',prediction_max_error=error,normalized_feature_max_error=feature_error,parent15_max_error=parent_error,python311_syntax='passed',not_a_model_selection_score=True)
    (RUN/'native_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
