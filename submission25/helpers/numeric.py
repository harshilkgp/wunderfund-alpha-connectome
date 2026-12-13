"""Exact integer-grid forest evaluation shared by selection and export checks."""
import numpy as np
from numba import njit


def heaps(models,trees=512):
    features=np.zeros((2,trees,63),np.int16)
    thresholds=np.zeros_like(features)
    leaves=np.zeros((2,trees,64),np.float64)
    for k,model in enumerate(models):
        info=model.dump_model(num_iteration=trees)['tree_info']
        assert len(info)==trees
        for t,tree in enumerate(info):
            def add(node,i,depth):
                if depth==6:
                    assert 'leaf_value' in node
                    leaves[k,t,i-63]=node['leaf_value']
                elif 'leaf_value' in node:
                    add(node,2*i+1,depth+1)
                    add(node,2*i+2,depth+1)
                else:
                    assert node['decision_type']=='<='
                    features[k,t,i]=node['split_feature']
                    threshold=int(np.floor(float(node['threshold'])*128))
                    assert -32768<=threshold<=32767,threshold
                    thresholds[k,t,i]=threshold
                    add(node['left_child'],2*i+1,depth+1)
                    add(node['right_child'],2*i+2,depth+1)
            add(tree['tree_structure'],0,0)
    return features,thresholds,leaves


@njit(nogil=True)
def predict_checkpoints(q,linear,features,thresholds,leaves):
    out=np.empty((4,len(q),2),np.float32)
    for row in range(len(q)):
        for k in range(2):
            total=0.
            checkpoint=0
            for t in range(features.shape[1]):
                node=0
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                total+=leaves[k,t,node-63]
                if t+1 in (64,128,256,512):
                    out[checkpoint,row,k]=np.float32(np.float64(linear[row,k])+total)
                    checkpoint+=1
    return out


@njit(nogil=True)
def predict_selected(q,linear,features,thresholds,leaves,trees):
    out=np.empty((len(q),2),np.float32)
    for row in range(len(q)):
        for k in range(2):
            total=0.
            for t in range(trees[k]):
                node=0
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                node=2*node+1+np.int32(q[row,features[k,t,node]]>thresholds[k,t,node])
                total+=leaves[k,t,node-63]
            out[row,k]=np.float32(np.float64(linear[row,k])+total)
    return out
