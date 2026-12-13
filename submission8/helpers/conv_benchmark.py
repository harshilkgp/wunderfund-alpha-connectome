"""Test an equivalent matrix formulation of the dilated convolutions."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));os.environ['OPENBLAS_NUM_THREADS']='1'
import types,copy,time,json,numpy as np,torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from submission8.helpers.model import TemporalNet
RUN=ROOT/'runs/v8_tcn'


def linear_forward(self,h,state):
    n=self.norm(h);joined=torch.cat((state.transpose(1,2),n),dim=1)
    joint=torch.cat((joined[:,:n.shape[1]],n),dim=2)
    weight=torch.cat((self.conv.weight[:,:,0],self.conv.weight[:,:,1]),dim=1)
    a,b=F.linear(joint,weight,self.conv.bias).chunk(2,dim=2)
    out=h+.5*self.dropout(torch.tanh(a)*torch.sigmoid(b))
    return out,joined[:,-self.dilation:].transpose(1,2).detach().clone()


def conv_forward(self,h,state):
    n=self.norm(h).transpose(1,2);joined=torch.cat((state,n),dim=2)
    a,b=self.conv(joined).chunk(2,dim=1)
    out=h+.5*self.dropout(torch.tanh(a)*torch.sigmoid(b)).transpose(1,2)
    return out,joined[:,:,-self.dilation:].detach().clone()


torch.set_num_threads(8);torch.set_num_interop_threads(1);threadpool_limits(1,user_api='blas')
np.finfo(np.float32);torch.set_flush_denormal(True);torch.manual_seed(812)
original=TemporalNet();original.load_state_dict(torch.load(RUN/'checkpoint.pt',map_location='cpu',weights_only=False)['model'])
for block in original.blocks:block.forward=types.MethodType(conv_forward,block)
linear=copy.deepcopy(original)
for block in linear.blocks:block.forward=types.MethodType(linear_forward,block)
x=torch.randn(1,2048,344);y=torch.randn(1,2048,2)
original.eval();linear.eval();p=original(x)[0];q=linear(x)[0]
torch.testing.assert_close(p,q,rtol=2e-5,atol=2e-5)
forward_max_error=float((p-q).abs().max().detach())
((p-y)**2).mean().backward();((q-y)**2).mean().backward()
max_grad_error=0.
for a,b in zip(original.parameters(),linear.parameters()):
    torch.testing.assert_close(a.grad,b.grad,rtol=2e-3,atol=2e-5)
    max_grad_error=max(max_grad_error,float((a.grad-b.grad).abs().max()))
records=[];x=torch.randn(1,20000,344);y=torch.randn(1,20000,2).clamp(-2,2)
for label,model,blas in [('conv_blas1',original,1),('linear_blas1',linear,1),('linear_blas8',linear,8)]:
    torch.set_num_threads(8);threadpool_limits(blas,user_api='blas');model.train();opt=torch.optim.AdamW(model.parameters(),lr=3e-4);times=[]
    for rep in range(4):
        start=time.perf_counter();p=model(x)[0];loss=(y.abs()*(p-y).square()).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();times.append(time.perf_counter()-start)
    result=dict(formulation=label,seconds=float(np.median(times[1:])),rows_per_second=20000/float(np.median(times[1:])))
    records.append(result);print(json.dumps(result),flush=True)
(RUN/'convolution_benchmark.json').write_text(json.dumps(dict(forward_max_error=forward_max_error,
    gradient_max_error=max_grad_error,records=records),indent=2))
