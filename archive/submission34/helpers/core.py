"""Target1-specialized readouts with a wider selected-input alternative."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission31.helpers.core import *
from torch import nn
RUN=ROOT/'runs/v34_target1_specialist';RUN.mkdir(parents=True,exist_ok=True)
BLENDS=(.125,.25,.5)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name(f'status.{os.getpid()}.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


class Head(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode;original=head26();rank=32 if mode=='full32' else 64
        with np.load(RUN/'feature_selection.npz') as z:indices=np.arange(922,dtype=np.int64) if mode=='full32' else z['selected'].copy();mean=z['q_mean'].copy()
        self.register_buffer('indices',torch.from_numpy(indices));self.project=nn.Linear(len(indices),rank);self.out=nn.Linear(rank*2,2);self.skip=nn.Linear(len(indices),2);self.dropout=nn.Dropout(.1)
        with torch.no_grad():
            missing=np.setdiff1d(np.arange(922),indices)
            self.project.weight[:32].copy_(original.project.weight[:,indices]);self.project.bias[:32].copy_(original.project.bias+original.project.weight[:,missing]@torch.from_numpy(mean[missing]))
            self.skip.weight.copy_(original.skip.weight[:,indices]);self.skip.bias.copy_(original.skip.bias+original.skip.weight[:,missing]@torch.from_numpy(mean[missing]))
            self.out.weight.zero_();self.out.weight[:,:32].copy_(original.out.weight[:,:32]);self.out.weight[:,rank:rank+32].copy_(original.out.weight[:,32:]);self.out.bias.copy_(original.out.bias)
    def forward(self,q):
        z=q[:,self.indices];h=torch.tanh(self.project(self.dropout(z)))
        return self.skip(z)+self.out(self.dropout(torch.cat((h,h.square()),dim=-1)))


def models():
    result={}
    for mode in ('full32','sparse64'):
        for epoch in range(1,9):
            path=RUN/f'{mode}_epoch_{epoch}.pt'
            if path.exists():
                net=Head(mode);net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['ema']);net.eval();result[f'{mode}_epoch{epoch}']=net
    return result
