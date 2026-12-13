"""A new causal TCN blended with an independently trained GRU representation."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from temporal_net import PredictionModel as NewNetwork
from legacy_gru import PredictionModel as OldNetwork


@njit
def combine(new,old,means,stds,blend,scales,powers,out):
    for k in range(2):
        a=(old[k]-means[0,k])/stds[0,k];b=(new[k]-means[1,k])/stds[1,k]
        v=(np.float32(1)-blend[k])*a+blend[k]*b
        out[k]=scales[k]*np.sign(v)*abs(v)**powers[k]


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        with np.load(root/'blend.npz',allow_pickle=False) as z:
            self.weights=tuple(np.ascontiguousarray(z[k],dtype=np.float32) for k in ('means','stds','blend','scales','powers'))
        self.new=NewNetwork(root/'network_weights.npz') if np.any(self.weights[2]>0) else None
        self.old=OldNetwork(root/'legacy_weights.npz') if np.any(self.weights[2]<1) else None
        self.zero=np.zeros(2,np.float32);self.output=np.zeros(2,np.float32)
    def predict(self,point):
        new=self.new.predict(point) if self.new is not None else self.zero
        old=self.old.predict(point) if self.old is not None else self.zero
        if not point.need_prediction:return None
        combine(new,old,*self.weights,self.output)
        return self.output.copy()
