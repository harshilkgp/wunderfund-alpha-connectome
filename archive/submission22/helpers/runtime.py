"""Public-scored model14 with one bounded recurrent-state residual."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from parent14 import PredictionModel as ParentModel,cnn_advance,gru_advance,spectral_advance,combine,head_advance

NAMES=('low','high','project','bproject','readout','breadout','skip','bskip','blend','distribution')


@njit
def advance(x,step,cnn,cweights,gru,gweights,spectral,sweights,base,pweights,head,hweights,parent_result,state,weights,result):
    cnn_advance(x,step,*cnn,*cweights)
    gru_advance(x,*gru,*gweights)
    spectral_advance(x,step,*spectral,*sweights)
    combine(cnn[7],gru[5],*pweights,base)
    head_advance(spectral[6],spectral[4],base,head,*hweights,parent_result)
    low,high,project,bproject,readout,breadout,skip,bskip,blend,distribution=weights
    z,h,q,logits,linear,raw=state
    for j in range(664):z[j]=min(max(head[0][j],low[j]),high[j])
    for j in range(128):z[664+j]=min(max(gru[0][j],low[664+j]),high[664+j])
    for j in range(128):z[792+j]=min(max(gru[1][j],low[792+j]),high[792+j])
    for k in range(2):z[920+k]=min(max(parent_result[k],low[920+k]),high[920+k])
    if len(h)>0:
        np.dot(project,z,h)
        for j in range(len(h)):
            h[j]=np.tanh(h[j]+bproject[j]);q[j]=h[j];q[len(h)+j]=h[j]*h[j]
        np.dot(readout,q,logits)
    else:
        logits[0]=np.float32(0);logits[1]=np.float32(0)
    if distribution[0]==0:
        np.dot(skip,z,linear)
        for k in range(2):raw[k]=logits[k]+breadout[k]+linear[k]+bskip[k]
    else:
        for k in range(2):
            largest=np.float32(-1e30)
            for j in range(9):largest=max(largest,logits[k*9+j]+breadout[k*9+j])
            mass=np.float32(0);mean=np.float32(0)
            for j in range(9):
                value=np.exp(logits[k*9+j]+breadout[k*9+j]-largest)
                mass+=value;mean+=value*np.float32(j*.5-2)
            raw[k]=mean/mass
    for k in range(2):result[k]=parent_result[k]+blend[k]*raw[k]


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
        root=Path(__file__).resolve().parent
        self.parent=ParentModel(build_kernel=False);self.seq=None;self.step=-1
        with np.load(root/'quadratic_weights.npz',allow_pickle=False) as z:
            weights=[np.ascontiguousarray(z[k],np.float32) for k in NAMES]
        for i in (2,4,6):weights[i]=np.asfortranarray(weights[i])
        self.weights=tuple(weights);rank=weights[2].shape[0];outputs=weights[4].shape[0]
        self.state=tuple(np.zeros(n,np.float32) for n in (922,rank,rank*2,outputs,2,2))
        self.output=np.zeros(2,np.float32);p=self.parent
        self.kernel=create_kernel((p.cstate,p.base.new.weights,p.gstate,p.base.old.weights,
            p.sstate,p.spectral.weights,p.base.output,p.base.weights,p.hstate,p.weights,p.output,self.state,self.weights,self.output))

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
