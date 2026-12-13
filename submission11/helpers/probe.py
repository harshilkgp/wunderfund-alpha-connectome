"""Verify exact public-model initialization and benchmark joint causal BPTT."""
from core import *
import json,time,importlib.util
from threadpoolctl import threadpool_limits
from submission8.helpers.data import Reader,features,normalizer
from submission8.helpers.model import TemporalNet
from utils import DataPoint


def main():
    RUN.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True);threadpool_limits(limits=1);torch.manual_seed(110101)
    model=JointNet();model.eval();reader=Reader('valid');x,y,mask=reader.read(0)
    fixed=fixed_features(x)
    cnn=TemporalNet();cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',weights_only=False,map_location='cpu')['model']);cnn.eval()
    torch.set_num_threads(4)
    with torch.no_grad():tcn=cnn(torch.from_numpy(features(x,normalizer())[None]))[0]
    torch.set_num_threads(1)
    with torch.no_grad():
        h0,_=model.lower(torch.from_numpy(x[None]));h1,_=model.backbone.upper(h0)
        raw=model.readout(h0,h1,torch.from_numpy(fixed[None]),tcn).numpy()[0]
    with np.load(BASE/'stack.npz') as z:expected=np.sign(raw)*abs(raw)**z['powers']*z['scales']
    sys.path.insert(0,str(BASE))
    try:
        spec=importlib.util.spec_from_file_location('joint_public_reference',BASE/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);reference=module.PredictionModel()
    finally:sys.path.pop(0)
    actual=[]
    for j,row in enumerate(x):
        p=reference.predict(DataPoint(0,j,j>=99,row))
        if j>=99:actual.append(p)
    error=float(abs(np.asarray(actual)-expected[99:]).max())
    assert error<2e-4,error
    print(json.dumps(dict(initial_public_prediction_error=error)),flush=True)
    results=[]
    for threads,batch in ((1,16),(1,32),(2,32)):
        torch.set_num_threads(threads)
        net=JointNet();net.train();opt=optimizer(net)
        begin=2048;a=begin-WARM;b=begin+STEPS
        xx=torch.from_numpy(np.tile(x[a:b][None],(batch,1,1)))
        ff=torch.from_numpy(np.tile(fixed[begin:b][None],(batch,1,1)))
        tt=tcn[:,begin:b].repeat(batch,1,1)
        yy=torch.from_numpy(np.tile(y[begin:b][None],(batch,1,1)))
        states=(h0[:,a-1:a].transpose(0,1).repeat(1,batch,1).contiguous(),
                h1[:,a-1:a].transpose(0,1).repeat(1,batch,1).contiguous())
        times=[]
        for _ in range(4):
            start=time.perf_counter()
            with torch.no_grad():s=net.warm(xx[:,:WARM],states)
            pred,_=net(xx[:,WARM:],tuple(v.detach() for v in s),ff,tt)
            loss=(yy.abs()*(pred-yy).square()).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            lower_grad=sum(float(p.grad.square().sum()) for p in net.lower.parameters())**.5
            upper_grad=sum(float(p.grad.square().sum()) for p in net.backbone.upper.parameters())**.5
            assert lower_grad>0 and upper_grad>0
            torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
            times.append(time.perf_counter()-start)
        seconds=float(np.median(times[1:]))
        result=dict(threads=threads,batch=batch,seconds=seconds,
                    four_pass_minutes=seconds*10748/batch*4/60,
                    lower_gradient=lower_grad,upper_gradient=upper_grad)
        results.append(result);print(json.dumps(result),flush=True)
    (RUN/'probe.json').write_text(json.dumps(dict(initial_public_prediction_error=error,throughput=results),indent=2))


if __name__=='__main__':main()
