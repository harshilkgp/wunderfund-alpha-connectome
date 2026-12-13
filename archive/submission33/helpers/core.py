"""Complement model26 with already computed CNN states and EMA features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission31.helpers.core import *
from submission31.helpers.core import Forecast as Baseline
from submission29.helpers.core import cnn
from submission12.helpers.fast_features import cnn_features
from submission8.helpers.data import normalizer,Reader
RUN=ROOT/'runs/v33_cnn_state_readout';RUN.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'runs/v28_memory_adapt';CNN=ROOT/'runs/v29_cnn_adapt'
BLENDS=(.125,.25,.5,1.)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


class Encoder:
    def __init__(self):self.net=cnn();self.norm=normalizer()
    def cached(self,d,rows):
        with torch.no_grad():
            h=torch.from_numpy(d['h5'][rows]);prior=torch.from_numpy(d['h5'][np.maximum(rows-1024,0)])
            previous=self.net.blocks[-1].norm(prior)*torch.from_numpy((rows>=1024)[:,None])
            joined=torch.cat((previous,self.net.blocks[-1].norm(h)),dim=-1);block=self.net.blocks[-1]
            w=torch.cat((block.conv.weight[:,:,0],block.conv.weight[:,:,1]),dim=-1)
            a,b=torch.nn.functional.linear(joined,w,block.conv.bias).chunk(2,dim=-1)
            n=self.net.final_norm(h+.5*torch.tanh(a)*torch.sigmoid(b)).numpy()
        return np.column_stack((n,d['cnn_current'])).astype(np.float32)
    def raw(self,x,rows):
        f=cnn_features(x,self.norm['mean'],self.norm['std'])
        with torch.no_grad():
            h=torch.relu(self.net.embed(torch.from_numpy(f[None])))
            for block,state in zip(self.net.blocks,self.net.initial(1)):h,_=block(h,state)
            n=self.net.final_norm(h).numpy()[0,rows]
        return np.column_stack((n,f[rows])).astype(np.float32)


def apply(ref,f,weights,blend):
    p=ref.copy();p[:,1]+=np.float32(blend)*(f@weights['coef']+weights['bias']);return p


def weights():
    names=json.loads((RUN/'training_complete.json').read_text())['names'];result={}
    for name in names:
        with np.load(RUN/f'{name}.npz') as z:result[name]={k:z[k] for k in z.files}
    return result
