"""Latent-state fusion over two frozen, causal public-scored backbones."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from legacy_gru import PredictionModel as RecurrentModel
from temporal_net import PredictionModel as TemporalModel
NAMES=('coef','bias','base_scales','base_powers','mean','std','w0','b0','w1','b1','w2','b2','skip','scales','powers')


@njit
def fuse_states(h0,h1,cnn_n,cnn_f,old_f,gru,tcn,state,coef,bias,base_scales,base_powers,mean,std,w0,b0,w1,b1,w2,b2,skip,scales,powers,out):
    context,hidden0,hidden1,linear=state
    context[:128]=h0;context[128:256]=h1;context[256:304]=cnn_n;context[304:416]=cnn_f[224:336]
    context[416:424]=old_f[105:113];context[424:432]=cnn_f[336:344];context[432:434]=gru;context[434:436]=tcn
    for j in range(len(context)):context[j]=min(max((context[j]-mean[j])/std[j],np.float32(-8)),np.float32(8))
    np.dot(w0,context,hidden0)
    for j in range(len(hidden0)):hidden0[j]=max(hidden0[j]+b0[j],np.float32(0))
    np.dot(w1,hidden0,hidden1)
    for j in range(len(hidden1)):hidden1[j]=max(hidden1[j]+b1[j],np.float32(0))
    np.dot(skip,context,linear)
    for k in range(2):
        base=bias[k]+coef[k,0]*gru[0]+coef[k,1]*gru[1]+coef[k,2]*tcn[0]+coef[k,3]*tcn[1]
        value=base_scales[k]*np.sign(base)*abs(base)**base_powers[k]+linear[k]+b2[k]
        for j in range(len(hidden1)):value+=w2[k,j]*hidden1[j]
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        self.old=RecurrentModel(root/'legacy_weights.npz');self.new=TemporalModel(root/'network_weights.npz')
        with np.load(root/'fusion_weights.npz',allow_pickle=False) as z:weights=[np.ascontiguousarray(z[k],dtype=np.float32) for k in NAMES]
        for index in (6,8):weights[index]=np.asfortranarray(weights[index])
        self.weights=tuple(weights);self.output=np.zeros(2,np.float32)
        self.fusion_state=(np.zeros(436,np.float32),np.zeros(64,np.float32),np.zeros(32,np.float32),np.zeros(2,np.float32))

    def predict(self,point):
        tcn=self.new.predict(point);gru=self.old.predict(point)
        if not point.need_prediction:return None
        fuse_states(self.old.h0,self.old.h1,self.new.n,self.new.f,self.old.f,gru,tcn,self.fusion_state,*self.weights,self.output)
        return self.output.copy()
