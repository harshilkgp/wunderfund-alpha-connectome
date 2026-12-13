"""Streaming latent/order-flow boosted residual over the public9 forecasters."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from backbone import PredictionModel as BaseModel,combine
from legacy_gru import advance as gru_advance
from temporal_net import advance as cnn_advance
from orderflow import update_tree_features


@njit
def advance(x,step,cnn,cweights,gru,gweights,public,pweights,extra,trees,calibration,context,out):
    cnn_advance(x,step,*cnn,*cweights);gru_advance(x,*gru,*gweights)
    ema,history,first=extra;update_tree_features(x,step,ema,history,first,context[436:])
    context[:128]=gru[0];context[128:256]=gru[1];context[256:304]=cnn[4];context[304:416]=cnn[2][224:336]
    context[416:424]=gru[4][105:113];context[424:432]=cnn[2][336:344];context[432:434]=gru[5];context[434:436]=cnn[7]
    combine(cnn[7],gru[5],*pweights,public)
    roots,targets,left,right,features,thresholds,leaves=trees;alpha,scales,powers=calibration;values=np.zeros(2,np.float64)
    for t in range(len(roots)):
        node=roots[t]
        while features[node]>=0:node=left[node] if context[features[node]]<=thresholds[node] else right[node]
        values[targets[t]]+=leaves[node]
    for k in range(2):
        raw=np.float32(public[k]+alpha[k]*values[k]);out[k]=scales[k]*np.sign(raw)*abs(raw)**powers[k]


_CLASSES={}


def create_kernel(values):
    fields=('cnn','cweights','gru','gweights','public','pweights','extra','trees','calibration','context','out');signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,cnn,cweights,gru,gweights,public,pweights,extra,trees,calibration,context,out):
                self.cnn=cnn;self.cweights=cweights;self.gru=gru;self.gweights=gweights;self.public=public;self.pweights=pweights
                self.extra=extra;self.trees=trees;self.calibration=calibration;self.context=context;self.out=out
            def advance(self,x,step):
                advance(x,step,self.cnn,self.cweights,self.gru,self.gweights,self.public,self.pweights,
                  self.extra,self.trees,self.calibration,self.context,self.out)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent;self.base=BaseModel();self.seq=None;self.step=-1
        self.context=np.empty(760,np.float32);self.output=np.empty(2,np.float32)
        self.extra=(np.empty((4,20),np.float64),np.empty((32,20),np.float32),np.empty(20,np.float32))
        with np.load(root/'trees.npz',allow_pickle=False) as z:
            self.trees=tuple(z[k].copy() for k in ('roots','targets','left','right','features','thresholds','leaves'))
            self.calibration=tuple(np.ascontiguousarray(z[k],np.float32) for k in ('alpha','scales','powers'))
        cnn=self.base.new;gru=self.base.old
        self.cstate=(cnn.ema,cnn.history,cnn.f,cnn.h,cnn.n,cnn.joint,cnn.q,cnn.output)
        self.gstate=(gru.h0,gru.h1,gru.ema,gru.extra,gru.f,gru.output,*gru.buffers)
        self.kernel=create_kernel((self.cstate,cnn.weights,self.gstate,gru.weights,self.base.output,self.base.weights,self.extra,self.trees,self.calibration,self.context,self.output))
    def predict(self,point):
        x=np.asarray(point.state,dtype=np.float32);step=int(point.step_in_seq)
        if x.shape!=(112,):raise ValueError('Expected112features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('Sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1;self.base.new.history.fill(0)
            old=self.base.old;old.h0.fill(0);old.h1.fill(0);old.ema[:]=np.clip(x,-6,6);old.extra[:]=old.weights[8]@old.ema[0]
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step;self.kernel.advance(x,step)
        return self.output.copy() if point.need_prediction else None
