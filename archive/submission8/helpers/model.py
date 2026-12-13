"""A new gated, dilated convolutional backbone; no organizer GRU weights."""
import torch
from torch import nn
from torch.nn import functional as F

DILATIONS=(1,4,16,64,256,1024)


class Block(nn.Module):
    def __init__(self,channels,dilation,dropout):
        super().__init__();self.dilation=dilation
        self.norm=nn.LayerNorm(channels,eps=1e-5)
        self.conv=nn.Conv1d(channels,channels*2,kernel_size=2,dilation=dilation)
        self.dropout=nn.Dropout(dropout)
    def forward(self,h,state):
        # The two kernel taps are a dense matrix multiply over concatenated
        # lagged/current normalized channels. It is the same causal convolution
        # with substantially faster full-sequence CPU backward on this machine.
        n=self.norm(h);joined=torch.cat((state.transpose(1,2),n),dim=1)
        joint=torch.cat((joined[:,:n.shape[1]],n),dim=2)
        weight=torch.cat((self.conv.weight[:,:,0],self.conv.weight[:,:,1]),dim=1)
        a,b=F.linear(joint,weight,self.conv.bias).chunk(2,dim=2)
        out=h+.5*self.dropout(torch.tanh(a)*torch.sigmoid(b))
        return out,joined[:,-self.dilation:].transpose(1,2).detach().clone()


class TemporalNet(nn.Module):
    def __init__(self,features=344,channels=48,dropout=.05):
        super().__init__();self.features=features;self.channels=channels
        self.embed=nn.Linear(features,channels)
        self.blocks=nn.ModuleList(Block(channels,d,dropout) for d in DILATIONS)
        self.final_norm=nn.LayerNorm(channels,eps=1e-5)
        self.head=nn.Linear(channels,2);self.skip=nn.Linear(features,2)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.skip.weight);nn.init.zeros_(self.skip.bias)
    def initial(self,batch):
        return [self.embed.weight.new_zeros((batch,self.channels,d)) for d in DILATIONS]
    def forward(self,x,states=None):
        states=self.initial(len(x)) if states is None else states
        h=torch.relu(self.embed(x));new=[]
        for block,state in zip(self.blocks,states):
            h,state=block(h,state);new.append(state)
        return self.head(self.final_norm(h))+self.skip(x),new
