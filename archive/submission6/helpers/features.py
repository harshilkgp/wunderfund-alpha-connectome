"""Causal features for a boosted correction to submission4; no target features."""
from pathlib import Path
import sys, os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import threading
import numpy as np
import onnx
from onnx import numpy_helper
import pyarrow.parquet as pq
from scipy.signal import lfilter
from submission3.helpers.refine_features import encoder
from submission2.helpers.improve_model import read_group

RUN=ROOT/'runs/boosted_v6'
FEATURE_COUNT=372
LOCAL=threading.local()

def ema(x,span):
    alpha=2/(span+1)
    result,_=lfilter([alpha],[1,-(1-alpha)],x,axis=0,zi=(1-alpha)*x[:1].astype(np.float64))
    return result.astype(np.float32)

def weights():
    return {v.name:numpy_helper.to_array(v).copy() for v in onnx.load(ROOT/'submission4/model.onnx').graph.initializer}

def extract(group,split,rich=False):
    if not hasattr(LOCAL,'session'):
        LOCAL.session=encoder()
        LOCAL.weights=weights()
        LOCAL.files={}
    if split not in LOCAL.files: LOCAL.files[split]=pq.ParquetFile(ROOT/'datasets'/f'{split}.parquet')
    tab,seq,need,x,y=read_group(LOCAL.files[split],int(group))
    w=LOCAL.weights
    zero=np.zeros((1,1,128),np.float32)
    names=['prediction','/blocks.1/gru/Transpose_output_0']
    if rich: names.append('/blocks.0/gru/Squeeze_output_0')
    outputs=LOCAL.session.run(names,
                             {'features':x[None],'hidden_0':zero,'hidden_1':zero})
    base,h=outputs[:2]
    base,h=base[0],h[0]
    clipped=np.clip(x,-6,6)
    fast=clipped-ema(clipped,32)
    slow=clipped-ema(clipped,512)
    a=clipped[:,104:112]
    f=np.concatenate([np.ones((20000,1),np.float32),clipped,h,fast,slow,
                      (a < -5).astype(np.float32),a*a,(a[:,:,None]*base[:,None,:]).reshape(20000,16),h*h],axis=1)
    projected=clipped@w['extra_projection']
    extra=np.concatenate([projected-ema(projected,s) for s in (8,128,2048)],axis=1)
    all_f=np.concatenate([f,extra],axis=1)
    hidden=np.maximum(all_f@w['head_w0']+w['head_b0'],0)
    hidden=np.maximum(hidden@w['head_w1']+w['head_b1'],0)
    raw=f@w['trained_readout']+hidden@w['head_w2']+w['head_b2']
    old=w['output_scale']*np.sign(raw)*np.abs(raw)**w['output_power']
    scored=need & tab['is_scored'].to_numpy() if 'is_scored' in tab.column_names else need
    result=dict(y=np.clip(y,-2,2),raw=raw,old=old,scored=scored)
    if rich:
        h0=outputs[2][:,0]
        changes=np.concatenate([np.zeros((1,112),np.float32),np.diff(clipped,axis=0)])
        result['rich']=np.concatenate([np.ones((20000,1),np.float32),raw,h0,h0*h0,changes,
                                       *[clipped-ema(clipped,s) for s in (8,128,2048)]],axis=1)
        assert result['rich'].shape==(20000,707)
    else:
        delta=np.concatenate([np.zeros((1,16),np.float32),np.diff(projected,axis=0)])
        volatility=ema(np.abs(delta),128)
        features=np.concatenate([clipped,h,base,raw,extra,fast[:,104:112],slow[:,104:112],
                                 fast@w['extra_projection'],slow@w['extra_projection'],delta,volatility],axis=1)
        assert features.shape==(20000,FEATURE_COUNT)
        result['x']=features
    return result
