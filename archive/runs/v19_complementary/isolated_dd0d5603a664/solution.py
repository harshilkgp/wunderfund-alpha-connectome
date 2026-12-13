"""One native callback for the parent model and conditional expert gates."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numba import njit, typeof
from native_math import matvec
from numba.experimental import jitclass
from parent15 import PredictionModel as ParentModel,advance as parent_advance

NAMES=('low','high','w0','b0','w1','b1','out','bout','blend','map_x','map_y','map_blend')


@njit
def conditional_advance(x,cnn,gru,spectral,fast,fastweights,base,state,low,high,w0,b0,w1,b1,out,bout,blend,map_x,map_y,map_blend,result):
    z,h0,h1,o=state
    z[:128]=gru[0];z[128:256]=gru[1];z[256:304]=cnn[4]
    z[304:400]=spectral[6];z[400:432]=fast[1];z[432:448]=fast[5]
    for j in range(8):z[448+j]=min(max(x[104+j],np.float32(-6)),np.float32(6))
    for j in range(len(z)):z[j]=min(max(z[j],low[j]),high[j])
    matvec(w0,z,h0)
    for j in range(32):h0[j]=max(h0[j]+b0[j],np.float32(0))
    matvec(w1,h0[:32],h1)
    for j in range(len(h1)):h1[j]=max(h1[j]+b1[j],np.float32(0))
    matvec(out,h1,o)
    result[0]=base[0]
    for k in range(1,2):
        rawbase=min(max(base[k],np.float32(-2)),np.float32(2))
        gr=min(max(gru[5][k],np.float32(-2)),np.float32(2))-rawbase
        cn=min(max(cnn[7][k],np.float32(-2)),np.float32(2))-rawbase
        de=(fast[7][k]+fastweights[8][k])+(fast[6][k]+fastweights[10][k])
        de=min(max(de,np.float32(-2)),np.float32(2))
        delta=o[0]+bout[0]+h0[32]+b0[32]
        delta+=np.float32(.25)*np.tanh(o[1]+bout[1])*gr
        delta+=np.float32(.25)*np.tanh(o[2]+bout[2])*cn
        delta+=np.float32(.25)*np.tanh(o[3]+bout[3])*de
        result[k]=base[k]+blend[k]*delta
    for k in range(2):
        if map_blend[k]==0:continue
        value=result[k];lo=0;hi=map_x.shape[1]-1
        if value<=map_x[k,lo]:mapped=map_y[k,lo]
        elif value>=map_x[k,hi]:mapped=map_y[k,hi]
        else:
            while hi-lo>1:
                middle=(lo+hi)//2
                if value<map_x[k,middle]:hi=middle
                else:lo=middle
            fraction=(value-map_x[k,lo])/(map_x[k,hi]-map_x[k,lo])
            mapped=map_y[k,lo]+fraction*(map_y[k,hi]-map_y[k,lo])
        result[k]=value+map_blend[k]*(mapped-value)


@njit
def advance(x,step,cnn,cweights,gru,gweights,spectral,sweights,prior,pweights,head,weights,base,state,condition,result):
    parent_advance(x,step,cnn,cweights,gru,gweights,spectral,sweights,prior,pweights,head,weights,base)
    conditional_advance(x,cnn,gru,spectral,head,weights,base,state,*condition,result)


_CLASSES={}


def create_kernel(values):
    fields=('cnn','cweights','gru','gweights','spectral','sweights','prior','pweights','head','weights','base','state','condition','result');signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,cnn,cweights,gru,gweights,spectral,sweights,prior,pweights,head,weights,base,state,condition,result):
                self.cnn=cnn;self.cweights=cweights;self.gru=gru;self.gweights=gweights;self.spectral=spectral;self.sweights=sweights
                self.prior=prior;self.pweights=pweights;self.head=head;self.weights=weights;self.base=base;self.state=state;self.condition=condition;self.result=result
            def advance(self,x,step):
                advance(x,step,self.cnn,self.cweights,self.gru,self.gweights,self.spectral,self.sweights,self.prior,self.pweights,self.head,self.weights,self.base,self.state,self.condition,self.result)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent;self.parent=ParentModel();self.seq=None;self.step=-1
        with np.load(root/'conditional_weights.npz',allow_pickle=False) as z:weights=[np.ascontiguousarray(z[k],np.float32) for k in NAMES]
        for j in (2,4,6):weights[j]=np.ascontiguousarray(weights[j])
        self.weights=tuple(weights);self.state=tuple(np.zeros(n,np.float32) for n in (456,33,16,4));self.output=np.zeros(2,np.float32);p=self.parent
        self.kernel=create_kernel((p.cstate,p.base.new.weights,p.gstate,p.base.old.weights,p.sstate,p.spectral.weights,p.prior,p.base.weights,p.hstate,p.weights,p.output,self.state,self.weights,self.output))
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
