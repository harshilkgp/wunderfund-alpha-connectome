"""Causal GRU, temporal readout and compact boosted residual correction."""
from pathlib import Path
import numpy as np
from numba import njit
from encoder import PredictionModel as Encoder
from tree_features import update_tree_features, tree_values,packed_values
from forest import forest_values


@njit
def finish(f,hidden,raw6,g,coef4,head4,bias4,bases,blends,roots,targets,nodes,leaves,state,max_depth):
    raw4=np.empty(2,np.float32)
    np.dot(coef4,f[:625],raw4)
    for k in range(2):
        delta=bias4[k]
        for j in range(32):delta+=head4[k,j]*hidden[j]
        raw4[k]+=delta
    g[324:326]=raw4
    correction=forest_values(g)
    out=np.empty(2,np.float32)
    for k in range(2):
        value=(raw6[k] if bases[k]==6 else raw4[k])+blends[k]*correction[k]
        out[k]=(1.5 if k==0 else 1.)*np.sign(value)*abs(value)**(1. if k==0 else .85)
    return out


class PredictionModel(Encoder):
    def __init__(self):
        super().__init__()
        with np.load(Path(__file__).with_name('trees.npz'),allow_pickle=False) as d:
            self.trees=tuple(d[k].copy() for k in ('roots','targets','left','right','features','thresholds','leaves'))
            self.coef4=np.ascontiguousarray(d['coef4']);self.head4=np.ascontiguousarray(d['head4']);self.bias4=d['bias4'].copy()
            self.bases=d['bases'].copy();self.blends=d['blends'].copy()
            self.packed=(d['packed_roots'].copy(),d['targets'].copy(),d['packed_nodes'].copy(),
                         d['packed_leaves'].copy(),np.zeros(len(d['targets']),np.int32),int(d['max_depth']))
        self.tree_ema=np.zeros((4,20),np.float64)
        self.tree_history=np.zeros((32,20),np.float32)
        self.tree_first=np.zeros(20,np.float32)
        self.tree_features=np.zeros(326,np.float32)

    def predict(self,point):
        super().predict(point)
        # step zero initializes all feature histories, including warm-up rows.
        update_tree_features(np.asarray(point.state,dtype=np.float32),self.step,self.tree_ema,
                             self.tree_history,self.tree_first,self.tree_features)
        if not point.need_prediction:return None
        return finish(self.f,self.buffers[7],self.buffers[8],self.tree_features,
                      self.coef4,self.head4,self.bias4,self.bases,self.blends,*self.packed)
