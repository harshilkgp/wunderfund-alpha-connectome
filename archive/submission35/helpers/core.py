"""Full-input64-unit heads, with shared-target and target1-only controls."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission31.helpers.core import *
from torch import nn
RUN=ROOT/'runs/v35_full64';RUN.mkdir(parents=True,exist_ok=True)
BLENDS=(.125,.25,.5)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name(f'status.{os.getpid()}.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


class Head(nn.Module):
    def __init__(self,mode='joint'):
        super().__init__();self.mode=mode;original=head26();self.project=nn.Linear(922,64);self.out=nn.Linear(128,2);self.skip=nn.Linear(922,2);self.dropout=nn.Dropout(.1)
        with torch.no_grad():
            self.project.weight[:32].copy_(original.project.weight);self.project.bias[:32].copy_(original.project.bias)
            self.skip.load_state_dict(original.skip.state_dict());self.out.weight.zero_();self.out.weight[:,:32].copy_(original.out.weight[:,:32]);self.out.weight[:,64:96].copy_(original.out.weight[:,32:]);self.out.bias.copy_(original.out.bias)
    def forward(self,q):
        h=torch.tanh(self.project(self.dropout(q)));return self.skip(q)+self.out(self.dropout(torch.cat((h,h.square()),dim=-1)))


def models():
    result={}
    for mode in ('joint','target1'):
        torch.manual_seed(350624);initial={k:v.clone() for k,v in Head(mode).state_dict().items()}
        for epoch in range(1,9):
            path=RUN/f'{mode}_epoch_{epoch}.pt'
            if path.exists():
                state=torch.load(path,map_location='cpu',weights_only=False)['ema']
                for factor in (.25,.5,1.):
                    net=Head(mode);net.load_state_dict({k:initial[k]+factor*(state[k]-initial[k]) for k in state});net.eval();result[f'{mode}_epoch{epoch}_weight{factor:g}']=net
    return result
