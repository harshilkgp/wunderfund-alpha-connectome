"""Joint calibration of two causal networks' four forecasts."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from temporal_net import PredictionModel as NewNetwork
from legacy_gru import PredictionModel as OldNetwork


@njit(inline='always')
def combine(new,old,coef,bias,scales,powers,out):
    for k in range(2):
        value=bias[k]+coef[k,0]*old[0]+coef[k,1]*old[1]+coef[k,2]*new[0]+coef[k,3]*new[1]
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        with np.load(root/'stack.npz',allow_pickle=False) as z:
            self.weights=tuple(np.ascontiguousarray(z[k],dtype=np.float32) for k in ('coef','bias','scales','powers'))
        self.new=NewNetwork(root/'network_weights.npz');self.old=OldNetwork(root/'legacy_weights.npz')
        self.output=np.zeros(2,np.float32)
    def predict(self,point):
        new=self.new.predict(point);old=self.old.predict(point)
        if not point.need_prediction:return None
        combine(new,old,*self.weights,self.output)
        return self.output.copy()
