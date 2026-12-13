import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
from fast_activations import fast_tanh
"""Public23 plus a compact, quantization-matched nonlinear state readout."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from parent23 import PredictionModel as Parent
NAMES=('mean','std','project','bproject','out','bout','skip','bskip','old_weight','new_weight','forest_features','forest_thresholds','forest_leaves','forest_blend','root_trees','raw_indices','pred_mode')


@njit(inline='always',fastmath={'contract','reassoc'})
def advance(x,step,parent,raw,base14,prior,state,weights,result):
    parent.advance(x,step)
    z,h,joint,delta,skip,hquant,rootout=state
    mean,std,project,bproject,out,bout,linear,blinear,old_weight,new_weight,forest_features,forest_thresholds,forest_leaves,forest_blend,root_trees,raw_indices,pred_mode=weights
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

    for j in range(128):
        hquant[j]=np.rint(joint[j]*np.float32(1024))
    for j in range(len(raw_indices)):
        hquant[128+j]=z[np.int32(raw_indices[j])]*np.float32(1024)
    for k in range(2):
        correction=np.float64(0)
        for t in range(np.int32(root_trees[k])):
            node=0
            for depth in range(3):
                feature=np.int32(forest_features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>forest_thresholds[k,t,node])
            correction+=forest_leaves[k,t,node-7]
        rootout[k]=result[k]+np.float32(correction)
    if pred_mode[0]!=0:
        for k in range(2):
            hquant[128+k]=np.rint(min(max(rootout[k],np.float32(-8)),np.float32(8))*np.float32(1024))
            hquant[130+k]=np.rint(min(abs(rootout[k]),np.float32(8))*np.float32(1024))
            difference=rootout[k]-result[k]
            hquant[132+k]=np.rint(min(max(difference,np.float32(-8)),np.float32(8))*np.float32(1024))
    for k in range(2):
        correction=np.float64(0)
        for t in range(np.int32(root_trees[k]),forest_features.shape[1]):
            node=0
            for depth in range(3):
                feature=np.int32(forest_features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>forest_thresholds[k,t,node])
            correction+=forest_leaves[k,t,node-7]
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
            def advance(self,x,step):advance(x,step,self.parent,self.raw,self.base14,self.prior,self.state,self.weights,self.result)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        self.parent=Parent();self.seq=None;self.step=-1
        with np.load(Path(__file__).with_name('neural_weights.npz'),allow_pickle=False) as z:
            weights=[np.ascontiguousarray(z[k],np.float64 if k=='forest_leaves' else np.int32 if k=='raw_indices' else np.float32) for k in NAMES]
        for i in (4,6):weights[i]=np.ascontiguousarray(weights[i])
        self.weights=tuple(weights)
        self.state=tuple(np.zeros(n,np.float32) for n in (928,64,128,2,2,138,2))
        self.output=np.zeros(2,np.float32)
        p=self.parent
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
