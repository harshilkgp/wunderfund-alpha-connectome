"""Compact causal neural readout with shallow conditional corrections."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from fast_activations import fast_tanh
from parent23 import PredictionModel as Parent

NAMES=('mean','std','project','bproject','out','bout','skip','bskip','old_weight','new_weight',
       'forest_features','forest_thresholds','forest_leaves','forest_blend','root_trees','innovation_indices','innovation_std')


@njit(inline='always',fastmath={'contract','reassoc'})
def advance(x,step,parent,raw,base14,prior,state,weights,result):
    parent.advance(x,step)
    z,h,joint,delta,skip,hquant,previous,rootout=state
    mean,std,project,bproject,out,bout,linear,blinear,old_weight,new_weight,features,thresholds,leaves,forest_blend,root_trees,innovation_indices,innovation_std=weights
    for j in range(922):
        v=np.float32((raw[j]-mean[j])/std[j])
        z[j]=np.float32(np.rint(v*np.float32(128))*np.float32(1/128))
    np.dot(project,z,h)
    for j in range(64):
        h[j]=fast_tanh(h[j]+bproject[j]);joint[j]=h[j];joint[j+64]=h[j]*h[j]
    np.dot(out,joint,delta);np.dot(linear,z,skip)
    for k in range(2):
        value=(skip[k]+blinear[k])+(delta[k]+bout[k])
        result[k]=base14[k]+old_weight[k]*(prior[k]-base14[k])+new_weight[k]*value
    if features.shape[1]==0:
        return
    for j in range(128):hquant[j]=np.rint(joint[j]*np.float32(1024))
    for k in range(2):
        correction=np.float64(0)
        for t in range(np.int32(root_trees[k])):
            node=0
            for depth in range(3):
                feature=np.int32(features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>thresholds[k,t,node])
            correction+=leaves[k,t,node-7]
        rootout[k]=result[k]+np.float32(correction)
        hquant[128+k]=np.rint(min(max(rootout[k],np.float32(-8)),np.float32(8))*np.float32(1024))
        hquant[130+k]=np.rint(min(abs(rootout[k]),np.float32(8))*np.float32(1024))
    count=len(innovation_indices)
    for j in range(count):
        current=min(max(x[np.int32(innovation_indices[j])],np.float32(-6)),np.float32(6))
        if step==0:previous[j]=current
        change=np.float32((current-previous[j])/innovation_std[j])
        change=min(max(change,np.float32(-8)),np.float32(8))
        quant=np.rint(change*np.float32(1024))
        hquant[132+j]=quant;hquant[132+count+j]=abs(quant)
        previous[j]=current
    for k in range(2):
        correction=np.float64(0)
        for t in range(np.int32(root_trees[k]),features.shape[1]):
            node=0
            for depth in range(3):
                feature=np.int32(features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>thresholds[k,t,node])
            correction+=leaves[k,t,node-7]
        result[k]=rootout[k]+np.float32(correction)


_CLASSES={}


def kernel(values):
    fields=('parent','raw','base14','prior','state','weights','result')
    signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,parent,raw,base14,prior,state,weights,result):
                self.parent=parent;self.raw=raw;self.base14=base14;self.prior=prior
                self.state=state;self.weights=weights;self.result=result
            def advance(self,x,step):
                advance(x,step,self.parent,self.raw,self.base14,self.prior,self.state,self.weights,self.result)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        self.parent=Parent();self.seq=None;self.step=-1
        with np.load(Path(__file__).with_name('neural_weights.npz'),allow_pickle=False) as z:
            weights=[np.ascontiguousarray(z[k],np.float64 if k=='forest_leaves' else np.float32) for k in NAMES]
        self.weights=tuple(weights)
        count=len(weights[-2])
        self.state=tuple(np.zeros(n,np.float32) for n in (928,64,128,2,2,132+2*count,count,2))
        self.output=np.zeros(2,np.float32);p=self.parent
        self.kernel=kernel((p.kernel,p.raw,p.parent.output,p.output,self.state,self.weights,self.output))

    def predict(self,point):
        x=np.asarray(point.state,np.float32);step=int(point.step_in_seq)
        if x.shape!=(112,):raise ValueError('Expected112features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('Sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1;p=self.parent.parent
            p.base.new.history.fill(0)
            g=p.base.old;g.h0.fill(0);g.h1.fill(0);g.ema[:]=np.clip(x,-6,6);g.extra[:]=g.weights[8]@g.ema[0]
            p.spectral.sr.fill(0);p.spectral.si.fill(0)
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step;self.kernel.advance(x,step)
        return self.output.copy() if point.need_prediction else None
