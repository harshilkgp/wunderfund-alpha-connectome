"""Causal CNN-GRU ensemble with a learned state-conditioned correction."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from native_math import matvec
from legacy_gru import PredictionModel as RecurrentNetwork
from temporal_net import PredictionModel as ConvolutionNetwork


@njit
def correct(h0,h1,f,tcn,gru,context,hidden,coef,bias,w0,b0,w1,b1,scales,powers,out):
    context[:128]=h0;context[128:256]=h1
    for j in range(8):context[256+j]=f[105+j]
    context[264:266]=tcn
    matvec(w0,context,hidden)
    for j in range(len(hidden)):hidden[j]=max(hidden[j]+b0[j],np.float32(0))
    for k in range(2):
        value=bias[k]+coef[k,0]*gru[0]+coef[k,1]*gru[1]+coef[k,2]*tcn[0]+coef[k,3]*tcn[1]
        value+=b1[k]
        for j in range(len(hidden)):value+=w1[k,j]*hidden[j]
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        self.old=RecurrentNetwork(root/'legacy_weights.npz')
        self.new=ConvolutionNetwork(root/'network_weights.npz')
        with np.load(root/'joint_weights.npz',allow_pickle=False) as z:
            weights=[np.ascontiguousarray(z[k],dtype=np.float32) for k in ('coef','bias','adapt0','adapt_b0','adapt1','adapt_b1','scales','powers')]
        weights[2]=np.ascontiguousarray(weights[2]);self.weights=tuple(weights)
        self.context=np.zeros(266,np.float32);self.hidden=np.zeros(32,np.float32);self.output=np.zeros(2,np.float32)

    def predict(self,point):
        tcn=self.new.predict(point);gru=self.old.predict(point)
        if not point.need_prediction:return None
        correct(self.old.h0,self.old.h1,self.old.f,tcn,gru,self.context,self.hidden,*self.weights,self.output)
        return self.output.copy()
