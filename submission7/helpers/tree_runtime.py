"""Numba streaming features and exported tree traversal; no LightGBM dependency."""
import numpy as np
from numba import njit


@njit
def update_tree_features(x, count, ema, history, first, out):
    """Update all state on every row; caller resets count to zero per sequence."""
    for j in range(112):
        out[j] = min(max(x[j], np.float32(-8)), np.float32(8))
    for j in range(52):
        out[112+j] = out[j]-out[52+j]
    drivers = np.empty(20,np.float32)
    pos=164
    dpos=0
    for instrument in range(2):
        offset=52*instrument
        for block in range(6):
            start=offset + (block*11 if block<4 else 44+(block-4)*4)
            length=11 if block<4 else 4
            total=np.float32(0)
            lo=out[start];hi=out[start]
            for j in range(length):
                value=out[start+j]
                total+=value
                lo=min(lo,value);hi=max(hi,value)
            mean=np.float32(total/length)
            variance=np.float32(0)
            for j in range(length):
                delta=out[start+j]-mean
                variance+=delta*delta
            std=np.float32(np.sqrt(variance/length))
            out[pos]=mean;out[pos+1]=std
            if block<4:
                out[pos+2]=lo;out[pos+3]=hi
                pos+=4
            else:
                pos+=2
            drivers[dpos]=mean;dpos+=1
    for j in range(8):drivers[12+j]=out[104+j]
    if count==0:
        for j in range(20):
            first[j]=drivers[j]
            for s in range(4):ema[s,j]=float(drivers[j])
    for s in range(4):
        span=8 if s==0 else 32 if s==1 else 128 if s==2 else 512
        alpha=2./(span+1)
        for j in range(20):
            ema[s,j]=alpha*drivers[j]+(1-alpha)*ema[s,j]
            if abs(ema[s,j])<1e-100:ema[s,j]=0.
            out[pos+j]=drivers[j]-ema[s,j]
        pos+=20
    for lag in (1,32):
        for j in range(20):
            prev=history[(count-lag)%32,j] if count>=lag else first[j]
            out[pos+j]=drivers[j]-prev
        pos+=20
    for j in range(20):history[count%32,j]=drivers[j]


@njit
def tree_values(features,roots,targets,left,right,split_features,thresholds,leaves):
    values=np.zeros(2,np.float64)
    for i in range(len(roots)):
        node=roots[i]
        while split_features[node]>=0:
            node=left[node] if features[split_features[node]]<=thresholds[node] else right[node]
        values[targets[i]]+=leaves[node]
    return values


@njit
def packed_values(features,roots,targets,nodes,leaves,state,max_depth):
    # Traverse all trees at each depth, exposing independent memory reads.
    state[:]=roots
    for depth in range(max_depth):
        active=False
        for t in range(len(state)):
            node=state[t]
            if node>=0:
                active=True
                record=nodes[node]
                state[t]=record['left'] if features[record['feature']]<=record['threshold'] else record['right']
        if not active:break
    out=np.zeros(2,np.float64)
    for t in range(len(state)):
        out[targets[t]]+=leaves[-state[t]-1]
    return out


class TreeRuntime:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            self.trees=tuple(z[k].copy() for k in ('roots','targets','left','right','features','thresholds','leaves'))
        self.ema=np.empty((4,20),np.float64)
        self.history=np.empty((32,20),np.float32)
        self.first=np.empty(20,np.float32)
        self.features=np.empty(324,np.float32)
        self.count=0

    def reset(self):
        self.count=0

    def update(self,x,need_prediction=True):
        update_tree_features(x,self.count,self.ema,self.history,self.first,self.features)
        self.count+=1
        return tree_values(self.features,*self.trees) if need_prediction else None
