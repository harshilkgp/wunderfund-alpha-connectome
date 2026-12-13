"""Causal GRU plus compact compiled boosted-tree correction."""
from pathlib import Path
import numpy as np
from numba import njit
from encoder import PredictionModel as Encoder

@njit
def tree_values(g, roots, targets, left, right, features, thresholds, leaves):
    result=np.zeros(2,np.float64)
    for t in range(len(roots)):
        node=roots[t]
        while features[node]>=0:
            node=left[node] if g[features[node]]<=thresholds[node] else right[node]
        result[targets[t]]+=leaves[node]
    return result

@njit
def calibrated(g,raw,roots,targets,left,right,features,thresholds,leaves,blends,scales,powers):
    correction=tree_values(g,roots,targets,left,right,features,thresholds,leaves)
    result=np.empty(2,np.float32)
    for k in range(2):
        value=raw[k]+blends[k]*correction[k]
        result[k]=scales[k]*np.sign(value)*abs(value)**powers[k]
    return result

@njit
def update_features(f,raw,h,base_w,base_b,projection,previous,vol,g):
    g[:112]=f[1:113]
    g[112:240]=h
    g[240:242]=base_w@h+base_b
    g[242:244]=raw
    g[244:292]=f[625:673]
    g[292:300]=f[345:353]
    g[300:308]=f[457:465]
    g[308:324]=projection@f[241:353]
    g[324:340]=projection@f[353:465]
    current=projection@f[1:113]
    for j in range(16):
        delta=current[j]-previous[j]
        vol[j]+=np.float32(2/129)*(abs(delta)-vol[j])
        g[340+j]=delta
        g[356+j]=vol[j]
        previous[j]=current[j]

class PredictionModel(Encoder):
    def __init__(self):
        super().__init__()
        with np.load(Path(__file__).resolve().parent/'trees.npz',allow_pickle=False) as p:
            self.trees=tuple(p[k].copy() for k in ('roots','targets','left','right','features','thresholds','leaves'))
            self.blends=p['blends'].copy();self.scales=p['scales'].copy();self.powers=p['powers'].copy()
        self.previous=np.zeros(16,np.float32)
        self.vol=np.zeros(16,np.float32)
        self.g=np.empty(372,np.float32)

    def predict(self,point):
        new=point.seq_ix!=self.seq
        super().predict(point)
        if new:
            self.previous[:]=self.weights[8]@self.f[1:113]
            self.vol.fill(0)
        update_features(self.f,self.output,self.h1,self.weights[6],self.weights[7],self.weights[8],
                        self.previous,self.vol,self.g)
        if not point.need_prediction: return None
        return calibrated(self.g,self.output,*self.trees,self.blends,self.scales,self.powers)
