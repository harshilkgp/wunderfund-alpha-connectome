"""One native callback for the parent model and conditional expert gates."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numba import njit, typeof
from numba.experimental import jitclass
from parent15 import PredictionModel as ParentModel

NAMES=('mean','std','w0','b0','w1','b1','out','bout','blend')


@njit
def conditional_advance(x,cnn,gru,spectral,fast,fastweights,base,state,mean,std,w0,b0,w1,b1,out,bout,blend,result):
    z,h0,h1,o=state
    z[:128]=gru[0];z[128:256]=gru[1];z[256:304]=cnn[4]
    z[304:400]=spectral[6];z[400:432]=fast[1];z[432:448]=fast[5]
    for j in range(8):z[448+j]=min(max(x[104+j],np.float32(-6)),np.float32(6))
    for j in range(len(z)):z[j]=min(max((z[j]-mean[j])/std[j],np.float32(-8)),np.float32(8))
    np.dot(w0,z,h0)
    for j in range(32):h0[j]=max(h0[j]+b0[j],np.float32(0))
    np.dot(w1,h0[:32],h1)
    for j in range(len(h1)):h1[j]=max(h1[j]+b1[j],np.float32(0))
    np.dot(out,h1,o)
    for k in range(2):
        rawbase=min(max(base[k],np.float32(-2)),np.float32(2))
        gr=min(max(gru[5][k],np.float32(-2)),np.float32(2))-rawbase
        cn=min(max(cnn[7][k],np.float32(-2)),np.float32(2))-rawbase
        de=(fast[7][k]+fastweights[8][k])+(fast[6][k]+fastweights[10][k])
        de=min(max(de,np.float32(-2)),np.float32(2))
        delta=o[k]+bout[k]+h0[32+k]
        delta+=np.float32(.25)*np.tanh(o[2+k]+bout[2+k])*gr
        delta+=np.float32(.25)*np.tanh(o[4+k]+bout[4+k])*cn
        delta+=np.float32(.25)*np.tanh(o[6+k]+bout[6+k])*de
        result[k]=base[k]+blend[k]*delta


_CLASSES={}


def create_kernel(parent,state,weights,result):
    values=(parent,state,weights,result);fields=('parent','state','weights','result');signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,parent,state,weights,result):
                self.parent=parent;self.state=state;self.weights=weights;self.result=result
            def advance(self,x,step):
                self.parent.advance(x,step)
                conditional_advance(x,self.parent.cnn,self.parent.gru,self.parent.spectral,self.parent.head,self.parent.weights,self.parent.result,self.state,*self.weights,self.result)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent;self.parent=ParentModel();self.seq=None;self.step=-1
        with np.load(root/'conditional_weights.npz',allow_pickle=False) as z:weights=[np.ascontiguousarray(z[k],np.float32) for k in NAMES]
        for j in (2,4,6):weights[j]=np.asfortranarray(weights[j])
        self.weights=tuple(weights);self.state=tuple(np.zeros(n,np.float32) for n in (456,34,16,8));self.output=np.zeros(2,np.float32)
        self.kernel=create_kernel(self.parent.kernel,self.state,self.weights,self.output)
    def predict(self,point):
        step=int(point.step_in_seq);x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected112features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('Sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1;p=self.parent
            p.base.new.history.fill(0);g=p.base.old;g.h0.fill(0);g.h1.fill(0);g.ema[:]=np.clip(x,-6,6);g.extra[:]=g.weights[8]@g.ema[0]
            p.spectral.sr.fill(0);p.spectral.si.fill(0)
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step;self.kernel.advance(x,step)
        return self.output.copy() if point.need_prediction else None
