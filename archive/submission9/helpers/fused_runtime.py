"""Single-call causal GRU/TCN stack; all memory resets at sequence boundaries."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from temporal_net import PredictionModel as TemporalNetwork,advance as temporal_advance
from legacy_gru import PredictionModel as RecurrentNetwork,advance as recurrent_advance


@njit
def advance(x,step,recurrent_state,recurrent_weights,temporal_state,temporal_weights,coef,bias,scales,powers,out):
    recurrent_args=(x,)+recurrent_state+recurrent_weights
    recurrent_advance(*recurrent_args)
    temporal_args=(x,step)+temporal_state+temporal_weights
    temporal_advance(*temporal_args)
    old=recurrent_state[5];new=temporal_state[7]
    for k in range(2):
        value=bias[k]+coef[k,0]*old[0]+coef[k,1]*old[1]+coef[k,2]*new[0]+coef[k,3]*new[1]
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        with np.load(root/'stack.npz',allow_pickle=False) as z:
            self.weights=tuple(np.ascontiguousarray(z[k],dtype=np.float32) for k in ('coef','bias','scales','powers'))
        self.new=TemporalNetwork(root/'network_weights.npz')
        self.old=RecurrentNetwork(root/'legacy_weights.npz')
        self.recurrent_state=(self.old.h0,self.old.h1,self.old.ema,self.old.extra,self.old.f,self.old.output)+self.old.buffers
        self.temporal_state=(self.new.ema,self.new.history,self.new.f,self.new.h,self.new.n,self.new.joint,self.new.q,self.new.output)
        self.output=np.zeros(2,np.float32);self.seq=None;self.step=-1

    def predict(self,point):
        step=int(point.step_in_seq);x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected 112 features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('A sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1
            self.old.h0.fill(0);self.old.h1.fill(0)
            self.old.ema[:]=np.clip(x,-6,6)
            self.old.extra[:]=self.old.weights[8]@self.old.ema[0]
            self.new.history.fill(0)
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step
        advance(x,step,self.recurrent_state,self.old.weights,self.temporal_state,self.new.weights,*self.weights,self.output)
        return self.output.copy() if point.need_prediction else None
