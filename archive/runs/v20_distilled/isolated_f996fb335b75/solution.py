"""Frozen model15 plus a distilled scalar correction and a tiny monotone link."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from parent15 import PredictionModel as ParentModel,cnn_advance,gru_advance,spectral_advance,correct,head_advance
from student_linear import scalar_readout
NAMES=('low','high','linear','bias','blend','map_x','map_y','map_blend')


@njit
def correction(x,cnn,gru,spectral,head,base,state,low,high,linear,bias,blend,map_x,map_y,map_blend,out):
    z,s=state;z[:128]=gru[0];z[128:256]=gru[1];z[256:304]=cnn[4];z[304:400]=spectral[6];z[400:432]=head[1];z[432:448]=head[5]
    for j in range(8):z[448+j]=min(max(x[104+j],np.float32(-6)),np.float32(6))
    for j in range(len(z)):z[j]=min(max(z[j],low[j]),high[j])
    np.dot(linear,z,s);out[0]=base[0];out[1]=base[1]+blend[0]*(s[0]+bias[0])
    for k in range(2):
        if map_blend[k]==0:continue
        value=out[k];lo=0;hi=map_x.shape[1]-1
        if value<=map_x[k,lo]:mapped=map_y[k,lo]
        elif value>=map_x[k,hi]:mapped=map_y[k,hi]
        else:
            while hi-lo>1:
                middle=(lo+hi)//2
                if value<map_x[k,middle]:hi=middle
                else:lo=middle
            fraction=(value-map_x[k,lo])/(map_x[k,hi]-map_x[k,lo]);mapped=map_y[k,lo]+fraction*(map_y[k,hi]-map_y[k,lo])
        out[k]=value+map_blend[k]*(mapped-value)


@njit
def advance(x,step,cnn,cweights,gru,gweights,spectral,sweights,prior,pweights,head,weights,base,state,condition,result):
    cnn_advance(x,step,*cnn,*cweights);gru_advance(x,*gru,*gweights);spectral_advance(x,step,*spectral,*sweights)
    correct(gru[0],gru[1],gru[4],cnn[7],gru[5],prior[0],prior[1],*pweights,prior[2])
    head_advance(spectral[6],spectral[4],prior[2],head,*weights,base)
    low,high,linear,bias,blend,map_x,map_y,map_blend=condition
    z,s=state;z[:128]=gru[0];z[128:256]=gru[1];z[256:304]=cnn[4];z[304:400]=spectral[6];z[400:432]=head[1];z[432:448]=head[5]
    for j in range(8):z[448+j]=min(max(x[104+j],np.float32(-6)),np.float32(6))
    for j in range(len(z)):z[j]=min(max(z[j],low[j]),high[j])
    s[0]=scalar_readout(linear,z);result[0]=base[0];result[1]=base[1]+blend[0]*(s[0]+bias[0])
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
            fraction=(value-map_x[k,lo])/(map_x[k,hi]-map_x[k,lo]);mapped=map_y[k,lo]+fraction*(map_y[k,hi]-map_y[k,lo])
        result[k]=value+map_blend[k]*(mapped-value)


_CLASSES={}
def create_kernel(values):
    fields=('cnn','cweights','gru','gweights','spectral','sweights','prior','pweights','head','weights','base','state','condition','result');signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,cnn,cweights,gru,gweights,spectral,sweights,prior,pweights,head,weights,base,state,condition,result):
                self.cnn=cnn;self.cweights=cweights;self.gru=gru;self.gweights=gweights;self.spectral=spectral;self.sweights=sweights;self.prior=prior;self.pweights=pweights
                self.head=head;self.weights=weights;self.base=base;self.state=state;self.condition=condition;self.result=result
            def advance(self,x,step):advance(x,step,self.cnn,self.cweights,self.gru,self.gweights,self.spectral,self.sweights,self.prior,self.pweights,self.head,self.weights,self.base,self.state,self.condition,self.result)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent;self.parent=ParentModel(build_kernel=False);self.seq=None;self.step=-1
        with np.load(root/'student_weights.npz',allow_pickle=False) as z:self.weights=tuple(np.ascontiguousarray(z[k],np.float32) for k in NAMES)
        self.state=(np.zeros(456,np.float32),np.zeros(1,np.float32));self.output=np.zeros(2,np.float32);p=self.parent
        self.kernel=create_kernel((p.cstate,p.base.new.weights,p.gstate,p.base.old.weights,p.sstate,p.spectral.weights,p.prior,p.base.weights,p.hstate,p.weights,p.output,self.state,self.weights,self.output))
    def predict(self,point):
        step=int(point.step_in_seq);x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected112features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('Sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1;p=self.parent;p.base.new.history.fill(0);g=p.base.old;g.h0.fill(0);g.h1.fill(0);g.ema[:]=np.clip(x,-6,6);g.extra[:]=g.weights[8]@g.ema[0];p.spectral.sr.fill(0);p.spectral.si.fill(0)
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step;self.kernel.advance(x,step);return self.output.copy() if point.need_prediction else None
