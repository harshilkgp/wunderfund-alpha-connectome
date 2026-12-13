"""Exact public14 plus numeric shallow forests over existing causal states."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from parent14 import PredictionModel as ParentModel,combine,head_advance
from temporal_net import fused_advance as cnn_advance
from legacy_gru import fused_advance as gru_advance
from spectral_net import fused_advance as spectral_advance
NAMES=('low','high','linear','bias','alpha','used','mean','std','targets','features','thresholds','leaves')


@njit(inline='always')
def advance(x,step,cnn,cweights,gru,gweights,spectral,sweights,base,pweights,head,hweights,parent_result,state,weights,result):
    cnn_advance(x,step,cnn,cweights)
    gru_advance(x,gru,gweights)
    spectral_advance(x,step,spectral,sweights)
    combine(cnn[7],gru[5],pweights[0],pweights[1],pweights[2],pweights[3],base)
    head_advance(spectral[6],spectral[4],base,head,hweights[0],hweights[1],hweights[2],hweights[3],hweights[4],hweights[5],hweights[6],hweights[7],hweights[8],hweights[9],hweights[10],hweights[11],hweights[12],hweights[13],parent_result)
    low,high,linear,bias,alpha,used,mean,std,targets,features,thresholds,leaves=weights
    raw,q,lin,values=state
    for j in range(664):raw[j]=min(max(head[0][j],low[j]),high[j])
    for j in range(128):raw[664+j]=min(max(gru[0][j],low[664+j]),high[664+j])
    for j in range(128):raw[792+j]=min(max(gru[1][j],low[792+j]),high[792+j])
    for k in range(2):raw[920+k]=min(max(parent_result[k],low[920+k]),high[920+k])
    np.dot(linear,raw,lin)
    for k in range(2):lin[k]+=bias[k];values[k]=0.
    for j in range(len(used)):
        z=np.float32((raw[used[j]]-mean[j])/std[j])
        q[j]=np.int16(np.rint(z*np.float32(128)))
    for t in range(len(targets)):
        # Complete depth-four heaps duplicate early leaves. Quantized input
        # comparisons are exactly equivalent to q_float <= threshold_float.
        node=0
        node=2*node+1+np.int32(q[features[t,node]]>thresholds[t,node])
        node=2*node+1+np.int32(q[features[t,node]]>thresholds[t,node])
        node=2*node+1+np.int32(q[features[t,node]]>thresholds[t,node])
        node=2*node+1+np.int32(q[features[t,node]]>thresholds[t,node])
        values[targets[t]]+=leaves[t,node-15]
    for k in range(2):
        delta=np.float32(np.float64(lin[k])+values[k]);result[k]=parent_result[k]+alpha[k]*delta


_CLASSES={}


def create_kernel(values):
    fields=('cnn','cweights','gru','gweights','spectral','sweights','base','pweights','head','hweights','parent_result','state','weights','result')
    signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,cnn,cweights,gru,gweights,spectral,sweights,base,pweights,head,hweights,parent_result,state,weights,result):
                self.cnn=cnn;self.cweights=cweights;self.gru=gru;self.gweights=gweights
                self.spectral=spectral;self.sweights=sweights;self.base=base;self.pweights=pweights
                self.head=head;self.hweights=hweights;self.parent_result=parent_result
                self.state=state;self.weights=weights;self.result=result
            def advance(self,x,step):
                advance(x,step,self.cnn,self.cweights,self.gru,self.gweights,self.spectral,self.sweights,self.base,self.pweights,self.head,self.hweights,self.parent_result,self.state,self.weights,self.result)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent;self.parent=ParentModel(build_kernel=False);self.seq=None;self.step=-1
        with np.load(root/'tree_weights.npz',allow_pickle=False) as z:
            weights=[np.ascontiguousarray(z[k]) for k in NAMES]
        weights[2]=np.ascontiguousarray(weights[2]);self.weights=tuple(weights)
        self.raw=np.zeros(922,np.float32);self.quantized=np.zeros(len(weights[5]),np.int16)
        self.state=(self.raw,self.quantized,np.zeros(2,np.float32),np.zeros(2,np.float64))
        self.output=np.zeros(2,np.float32);p=self.parent
        self.kernel=create_kernel((p.cstate,p.base.new.weights,p.gstate,p.base.old.weights,p.sstate,p.spectral.weights,
                                   p.base.output,p.base.weights,p.hstate,p.weights,p.output,self.state,self.weights,self.output))
    def predict(self,point):
        step=int(point.step_in_seq);x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected112features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('Sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1;p=self.parent;p.base.new.history.fill(0)
            g=p.base.old;g.h0.fill(0);g.h1.fill(0);g.ema[:]=np.clip(x,-6,6);g.extra[:]=g.weights[8]@g.ema[0]
            p.spectral.sr.fill(0);p.spectral.si.fill(0)
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step;self.kernel.advance(x,step)
        return self.output.copy() if point.need_prediction else None
