"""Compiled readout using both GRU layers and additional causal time scales."""
from pathlib import Path
import numpy as np
from numba import njit, types
from numba.experimental import jitclass
from encoder import PredictionModel as Encoder, advance

@njit(inline='always')
def additional_features(f,raw,h0,previous,averages,features):
    features[0]=1
    features[1]=raw[0];features[2]=raw[1]
    for j in range(128):
        features[3+j]=h0[j]
        features[131+j]=h0[j]*h0[j]
    for j in range(112):
        x=f[1+j]
        features[259+j]=x-previous[j]
        previous[j]=x
        averages[0,j]+=(2/9)*(x-averages[0,j])
        averages[1,j]+=(2/129)*(x-averages[1,j])
        averages[2,j]+=(2/2049)*(x-averages[2,j])
        features[371+j]=x-np.float32(averages[0,j])
        features[483+j]=x-np.float32(averages[1,j])
        features[595+j]=x-np.float32(averages[2,j])

@njit(inline='always')
def readout(raw,features,coef,blends,scales,powers):
    correction=coef@features
    result=np.empty(2,np.float32)
    for k in range(2):
        value=raw[k]+blends[k]*correction[k]
        result[k]=scales[k]*np.sign(value)*abs(value)**powers[k]
    return result

@njit(inline='always')
def complete_step(x,h0,h1,ema,extra,f,output,weights,previous,averages,features,coef,blends,scales,powers):
    # One Python-to-Numba dispatch for the recurrent encoder and new readout.
    advance(x,h0,h1,ema,extra,f,output,*weights)
    additional_features(f,output,h0,previous,averages,features)
    return readout(output,features,coef,blends,scales,powers)

_vector=types.float32[::1]
_matrix=types.float32[:,::1]
_weight_type=types.Tuple(tuple(_matrix if rank==2 else _vector
                              for rank in (2,2,1,2,2,1,2,1,2,2,2,1,2,1,2,1,1,1)))

@jitclass([('weights',_weight_type),('h0',_vector),('h1',_vector),('ema',_matrix),('extra',_matrix),
           ('f',_vector),('output',_vector),('previous',_vector),('averages',types.float64[:,::1]),
           ('features',_vector),('coef',_matrix),('blends',_vector),('scales',_vector),('powers',_vector)])
class NativeState:
    """Keep array descriptors native instead of unboxing them on every row."""
    def __init__(self,weights,h0,h1,ema,extra,f,output,previous,averages,features,coef,blends,scales,powers):
        self.weights=weights;self.h0=h0;self.h1=h1;self.ema=ema;self.extra=extra
        self.f=f;self.output=output;self.previous=previous;self.averages=averages;self.features=features
        self.coef=coef;self.blends=blends;self.scales=scales;self.powers=powers

    def step(self,x):
        return complete_step(x,self.h0,self.h1,self.ema,self.extra,self.f,self.output,self.weights,
                             self.previous,self.averages,self.features,self.coef,self.blends,self.scales,self.powers)

class PredictionModel(Encoder):
    def __init__(self):
        super().__init__()
        with np.load(Path(__file__).resolve().parent/'readout.npz',allow_pickle=False) as p:
            self.coef=np.ascontiguousarray(p['coef'].T)
            self.blends=p['blends'].copy();self.scales=p['scales'].copy();self.powers=p['powers'].copy()
        self.previous=np.zeros(112,np.float32)
        self.averages=np.zeros((3,112),np.float64)
        self.additional=np.empty(707,np.float32)
        self.native=NativeState(self.weights,self.h0,self.h1,self.ema,self.extra,self.f,self.output,
                                self.previous,self.averages,self.additional,self.coef,self.blends,self.scales,self.powers)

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
        result=self.native.step(x)
        return result if point.need_prediction else None
