"""Compiled readout using both GRU layers and additional causal time scales."""
from pathlib import Path
import numpy as np
from numba import njit
from encoder import PredictionModel as Encoder, advance

@njit
def additional_features(f,raw,h0,previous,averages,features):
    features[0]=1
    features[1:3]=raw
    features[3:131]=h0
    features[131:259]=h0*h0
    for j in range(112):
        x=f[1+j]
        features[259+j]=x-previous[j]
        previous[j]=x
        for s in range(3):
            alpha=2/(9 if s==0 else 129 if s==1 else 2049)
            averages[s,j]+=alpha*(x-averages[s,j])
            features[371+112*s+j]=x-np.float32(averages[s,j])

@njit
def readout(raw,features,coef,blends,scales,powers):
    correction=coef@features
    result=np.empty(2,np.float32)
    for k in range(2):
        value=raw[k]+blends[k]*correction[k]
        result[k]=scales[k]*np.sign(value)*abs(value)**powers[k]
    return result

@njit
def complete_step(x,h0,h1,ema,extra,f,output,weights,previous,averages,features,coef,blends,scales,powers):
    # One Python-to-Numba dispatch for the recurrent encoder and new readout.
    advance(x,h0,h1,ema,extra,f,output,*weights)
    additional_features(f,output,h0,previous,averages,features)
    return readout(output,features,coef,blends,scales,powers)

class PredictionModel(Encoder):
    def __init__(self):
        super().__init__()
        with np.load(Path(__file__).resolve().parent/'readout.npz',allow_pickle=False) as p:
            self.coef=np.ascontiguousarray(p['coef'].T)
            self.blends=p['blends'].copy();self.scales=p['scales'].copy();self.powers=p['powers'].copy()
        self.previous=np.zeros(112,np.float32)
        self.averages=np.zeros((3,112),np.float64)
        self.additional=np.empty(707,np.float32)

    def predict(self,point):
        step=int(point.step_in_seq)
        x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected 112 features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('A new sequence must start at zero')
            self.seq=point.seq_ix;self.step=-1
            self.h0.fill(0);self.h1.fill(0)
            self.previous[:]=np.clip(x,-6,6)
            self.ema[:]=self.previous
            self.extra[:]=self.weights[8]@self.previous
            self.averages[:]=self.previous
        if step!=self.step+1:raise ValueError('Rows must arrive in sequence order')
        self.step=step
        result=complete_step(x,self.h0,self.h1,self.ema,self.extra,self.f,self.output,self.weights,
                             self.previous,self.averages,self.additional,self.coef,self.blends,self.scales,self.powers)
        return result if point.need_prediction else None
