"""Causal spectral state-space model, independently implemented from S4D math.

Concept reference: Gu et al., NeurIPS2022, arxiv:2206.11893. This implementation
uses bounded-input diagonal oscillators, gated residual mixing, explicit chunk
states and a metric-aligned two-target head. No external data or model weights.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SpectralMemory(nn.Module):
    def __init__(self,channels,modes):
        super().__init__();self.channels=channels;self.modes=modes
        # Time constants span8..4096 events at initialization, with distinct
        # oscillation frequencies in each channel's memory bank.
        tau=torch.exp(torch.linspace(math.log(8),math.log(4096),channels))
        tau=tau[torch.randperm(channels)]
        self.log_dt=nn.Parameter(torch.log(2/tau))
        self.log_decay=nn.Parameter(torch.full((channels,modes),math.log(.5)))
        self.frequency=nn.Parameter(math.pi*torch.arange(modes).float().expand(channels,-1).clone())
        self.coefficient=nn.Parameter(torch.randn(channels,modes,2)/math.sqrt(2*modes))
        self.direct=nn.Parameter(torch.ones(channels))
        self._eval_cache_enabled=True;self._eval_kernel_key=None;self._eval_kernel_spectrum=None

    def discrete(self):
        dt=self.log_dt.clamp(-10,0).exp()[:,None]
        log_radius=-dt*self.log_decay.clamp(-5,3).exp()
        angle=dt*self.frequency
        log_a=torch.complex(log_radius,angle)
        a=log_a.exp();b=-torch.expm1(log_radius)
        c=torch.view_as_complex(self.coefficient.contiguous())
        return log_a,a,b,c

    def forward(self,u,state=None,need_final=True):
        # u: B,T,C. FFT convolution is linear (zero-padded to >=2T), causal.
        batch,length,channels=u.shape
        fft_length=1<<(2*length-1).bit_length()
        cache=bool(self._eval_cache_enabled and not self.training and not torch.is_grad_enabled() and state is None and not need_final)
        key=None
        if cache:
            key=(length,u.dtype,u.device,self.log_dt._version,self.log_decay._version,self.frequency._version,self.coefficient._version)
            if self._eval_kernel_key==key:
                spectrum=torch.fft.rfft(u.transpose(1,2),n=fft_length)
                response=torch.fft.irfft(spectrum*self._eval_kernel_spectrum[None],n=fft_length)[...,:length]
                return response.transpose(1,2)+u*self.direct,None
        log_a,a,b,c=self.discrete()
        t=torch.arange(length,device=u.device,dtype=u.dtype)
        powers=torch.exp(log_a[...,None]*t)
        kernel=2*((c*b)[...,None]*powers).real.sum(1)
        kernel_spectrum=torch.fft.rfft(kernel,n=fft_length)
        if cache:self._eval_kernel_key=key;self._eval_kernel_spectrum=kernel_spectrum.detach()
        spectrum=torch.fft.rfft(u.transpose(1,2),n=fft_length)
        response=torch.fft.irfft(spectrum*kernel_spectrum[None],n=fft_length)[...,:length]
        if state is not None:
            # s[-1] contributes C*A^(t+1)*s[-1], never future inputs.
            homogeneous=2*((state*c[None]*a[None])[...,None]*powers[None]).real.sum(2)
            response=response+homogeneous
        response=response.transpose(1,2)+u*self.direct
        # State at the last real input, with no FFT padding counted as a step.
        final=None
        if need_final:
            reverse=u.flip(1).transpose(1,2)
            final=(powers[None]*reverse[:,:,None]).sum(-1)*b[None]
            if state is not None:final=final+state*(a**length)[None]
            final=final.detach()
        return response,final


class SpectralBlock(nn.Module):
    def __init__(self,channels,modes,dropout):
        super().__init__();self.norm=nn.LayerNorm(channels,eps=1e-5)
        self.project=nn.Linear(channels,channels*2)
        self.memory=SpectralMemory(channels,modes)
        self.mix=nn.Linear(channels,channels)
        self.dropout=nn.Dropout(dropout)

    def forward(self,h,state=None,need_final=True):
        value,gate=self.project(self.norm(h)).chunk(2,dim=-1)
        y,state=self.memory(torch.tanh(value),state,need_final)
        delta=self.mix(torch.tanh(y)*torch.sigmoid(gate))
        return h+.5*self.dropout(delta),state


class SpectralNet(nn.Module):
    def __init__(self,features=568,channels=48,modes=8,layers=4,dropout=.05,stride=4):
        super().__init__()
        self.config=dict(features=features,channels=channels,modes=modes,layers=layers,dropout=dropout,stride=stride)
        self.stride=stride
        self.embed=nn.Linear(features,channels)
        self.blocks=nn.ModuleList(SpectralBlock(channels,modes,dropout) for _ in range(layers))
        self.norm=nn.LayerNorm(channels,eps=1e-5)
        self.head=nn.Linear(channels,2);self.skip=nn.Linear(features,2)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.skip.weight);nn.init.zeros_(self.skip.bias)

    def forward(self,x,states=None,return_states=True):
        # Multi-rate memory: expensive nonlinear state updates every4 events;
        # a current-row feature head still predicts on EVERY event. EMA inputs
        # are updated from all rows. Chunk state explicitly retains clock phase
        # and the last latent forecast, including irregular chunk boundaries.
        if states is None:
            layers=[None]*len(self.blocks);phase=0;held=x.new_zeros((len(x),2))
        else:layers=states['layers'];phase=states['phase'];held=states['held']
        first=(-phase)%self.stride;slow=x[:,first::self.stride];new=layers
        if slow.shape[1]:
            h=torch.relu(self.embed(slow));new=[]
            for block,state in zip(self.blocks,layers):
                h,state=block(h,state,return_states);new.append(state)
            latent=self.head(self.norm(h))
            prefix=held[:,None].expand(-1,first,-1)
            expanded=torch.cat((prefix,latent.repeat_interleave(self.stride,dim=1)),dim=1)[:,:x.shape[1]]
            held=latent[:,-1].detach()
        else:expanded=held[:,None].expand(-1,x.shape[1],-1)
        final=dict(layers=new,phase=(phase+x.shape[1])%self.stride,held=held) if return_states else None
        return expanded+self.skip(x),final


def optimizer(model,lr=5e-4):
    normal=[];memory=[]
    for name,p in model.named_parameters():
        (memory if any(q in name for q in ('log_dt','log_decay','frequency')) else normal).append(p)
    return torch.optim.AdamW([dict(params=normal,lr=lr,weight_decay=1e-4),
                               dict(params=memory,lr=lr*.2,weight_decay=0)],lr=lr)
