"""Training-only transforms and causal features for the bounded refinement run."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import pyarrow.parquet as pq
from scipy.signal import lfilter
from submission2.helpers.improve_model import extract, read_group, ROOT

RUN=ROOT/'runs/refinement_v3'

def initialize():
    RUN.mkdir(parents=True,exist_ok=True)
    path=RUN/'transforms.npz'
    if path.exists():
        return dict(np.load(path))
    source=onnx.load(ROOT/'runs/temporal_readout/submission/model.onnx')
    coef=next(numpy_helper.to_array(v) for v in source.graph.initializer if v.name=='trained_readout')
    with np.load(ROOT/'runs/temporal_readout/full_feature_prefix_stats.npz') as p:
        a=p['a']
    pooled=.5*(a[0]/a[0,0,0]+a[1]/a[1,0,0])
    mean=pooled[0]
    std=np.sqrt(np.maximum(np.diag(pooled)-mean*mean,.0025))
    cov=pooled[1:113,1:113]-np.outer(mean[1:113],mean[1:113])
    scale=std[1:113]
    ev,vec=np.linalg.eigh(cov/scale[:,None]/scale[None,:])
    projection=vec[:,-16:]/scale[:,None]/np.sqrt(np.maximum(ev[-16:],1e-6))
    mean=np.r_[mean[1:],np.zeros(48)].astype(np.float32)
    std=np.r_[std[1:],np.ones(48)].astype(np.float32)
    np.savez(path,coef=coef,mean=mean,std=std,projection=projection.astype(np.float32))
    return dict(np.load(path))

def encoder():
    m=onnx.load(ROOT/'baseline/baseline.onnx')
    m.graph.input[0].type.tensor_type.shape.dim[1].dim_param='steps'
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_param='steps'
    m.graph.output.append(helper.make_tensor_value_info('/blocks.1/gru/Transpose_output_0',TensorProto.FLOAT,[1,'steps',128]))
    m.graph.output.append(helper.make_tensor_value_info('/blocks.0/gru/Squeeze_output_0',TensorProto.FLOAT,['steps',1,128]))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    opts.add_session_config_entry('session.set_denormal_as_zero','1')
    return ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])

def extra_features(x,projection):
    projected=np.clip(x,-6,6)@projection
    parts=[]
    for span in (8,128,2048):
        alpha=2/(span+1)
        ema,_=lfilter([alpha],[1,-(1-alpha)],projected,axis=0,
                       zi=((1-alpha)*projected[:1]).astype(np.float64))
        parts.append((projected-ema).astype(np.float32))
    return np.concatenate(parts,axis=1)

def prepare(group,path,transforms,training=True):
    # Thread-local sessions avoid duplicate framework imports and excess RAM.
    import threading
    if not hasattr(prepare,'local'):
        prepare.local=threading.local()
    local=prepare.local
    if not hasattr(local,'session'):
        local.session=encoder()
    if not hasattr(local,'path') or local.path!=str(path):
        local.pf=pq.ParquetFile(path)
        local.path=str(path)
    table,seq,need,x,y=read_group(local.pf,group)
    zeros=np.zeros((1,1,128),np.float32)
    names=['prediction','/blocks.1/gru/Transpose_output_0']
    if training: names.append('/blocks.0/gru/Squeeze_output_0')
    outputs=local.session.run(names,{'features':x[None],'hidden_0':zeros,'hidden_1':zeros})
    base,h=outputs[0][0],outputs[1][0]
    clipped=np.clip(x,-6,6)
    parts=[np.ones((len(x),1),np.float32),clipped,h]
    for span in (32,512):
        alpha=2/(span+1)
        ema,_=lfilter([alpha],[1,-(1-alpha)],clipped,axis=0,zi=((1-alpha)*clipped[:1]).astype(np.float64))
        parts.append((clipped-ema).astype(np.float32))
    a=clipped[:,104:112]
    parts += [(a < -5).astype(np.float32),a*a,(a[:,:,None]*base[:,None,:]).reshape(len(x),16),h*h]
    f=np.concatenate(parts,axis=1)
    current=f@transforms['coef']
    extra=extra_features(x,transforms['projection'])
    features=np.concatenate([f[:,1:],extra],axis=1)
    features=(features-transforms['mean'])/transforms['std']
    result={'group':group,'features':features,'reference':current,'y':np.clip(y,-2,2),'need':need}
    if training:
        h0=outputs[2][:,0]
        previous=np.concatenate([np.zeros((1,128),np.float32),h[:-1]])
        c=transforms['coef']
        fixed=current-h@c[113:241]-(h*h)@c[497:625]-(a[:,:,None]*base[:,None,:]).reshape(len(x),16)@c[481:497]
        result.update(h0=h0,previous=previous,hidden=h,a=a,fixed=fixed)
    elif 'is_scored' in table.column_names:
        result['mask']=need & table['is_scored'].to_numpy().astype(bool)
        result['x']=x
        result['raw_features']=f
    return result
