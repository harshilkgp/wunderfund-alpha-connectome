"""Export either refinement without changing the causal callback contract."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto
from submission3.helpers.refine_features import ROOT,RUN
from submission2.helpers.fuse_readout import fuse

def gru_source(state,path,blend=1.0):
    m=onnx.load(ROOT/'baseline/baseline.onnx')
    def order(value):
        a=value.detach().cpu().numpy()
        return np.concatenate([a[128:256],a[:128],a[256:]],axis=0)
    replacements={'onnx::GRU_183':order(state['weight_ih'])[None],
                  'onnx::GRU_184':order(state['weight_hh'])[None],
                  'onnx::GRU_185':np.concatenate([order(state['bias_ih']),order(state['bias_hh'])])[None]}
    for i,v in enumerate(m.graph.initializer):
        if v.name in replacements:
            updated=((1-blend)*numpy_helper.to_array(v)+blend*replacements[v.name]).astype(np.float32)
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(updated,v.name))
    onnx.save(m,path)
    return path

def export_head(state,transforms,path,blend=(1.,1.),scale=(1.,1.)):
    scale=np.asarray(scale,np.float32)
    blend=np.asarray(blend,np.float32)
    fuse(ROOT/'baseline/baseline.onnx',path,transforms['coef']*scale)
    m=onnx.load(path)
    g=m.graph
    for n in g.node:
        for i,name in enumerate(n.output):
            if name=='prediction': n.output[i]='reference_prediction'
    def const(name,value):
        g.initializer.append(numpy_helper.from_array(np.asarray(value),name))
    def node(op,inputs,out,**kw):
        g.node.append(helper.make_node(op,inputs,[out],**kw))
    const('extra_projection',transforms['projection'])
    const('extra_alphas',np.asarray([2/9,2/129,2/2049],np.float32).reshape(3,1,1))
    const('extra_shape',np.array([1,1,48],np.int64))
    g.input.append(helper.make_tensor_value_info('extra_ema',TensorProto.FLOAT,[3,1,16]))
    node('MatMul',['clipped_features','extra_projection'],'projected_inputs')
    node('Sub',['projected_inputs','extra_ema'],'extra_delta')
    node('Mul',['extra_delta','extra_alphas'],'extra_update')
    node('Add',['extra_ema','extra_update'],'next_extra_ema')
    node('Sub',['projected_inputs','next_extra_ema'],'extra_deviations')
    node('Reshape',['extra_deviations','extra_shape'],'extra_flat')
    node('Concat',['readout_features','extra_flat'],'head_inputs',axis=2)
    # Fold feature centering/scaling into the first affine layer.
    w=state['net.0.weight'].detach().cpu().numpy().T/transforms['std'][:,None]
    b=state['net.0.bias'].detach().cpu().numpy()-transforms['mean']@w
    w=np.concatenate([np.zeros((1,64),np.float32),w],axis=0)
    previous='head_inputs'
    for j,idx in enumerate((0,2,4)):
        if j:
            w=state[f'net.{idx}.weight'].detach().cpu().numpy().T.copy()
            b=state[f'net.{idx}.bias'].detach().cpu().numpy().copy()
        if j==2:
            w=w*(blend*scale)[None,:]
            b=b*blend*scale
        const(f'head_w{j}',w.astype(np.float32))
        const(f'head_b{j}',b.astype(np.float32))
        node('MatMul',[previous,f'head_w{j}'],f'head_mm{j}')
        node('Add',[f'head_mm{j}',f'head_b{j}'],f'head_affine{j}')
        previous=f'head_affine{j}'
        if j<2:
            node('Relu',[previous],f'head_relu{j}')
            previous=f'head_relu{j}'
    node('Add',['reference_prediction',previous],'prediction')
    g.output.append(helper.make_tensor_value_info('next_extra_ema',TensorProto.FLOAT,[3,1,16]))
    onnx.checker.check_model(m)
    onnx.save(m,path)

def dynamic_backbone(path):
    import onnxruntime as ort
    m=onnx.load(path)
    m.graph.input[0].type.tensor_type.shape.dim[1].dim_param='steps'
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_param='steps'
    m.graph.output.append(helper.make_tensor_value_info('/blocks.1/gru/Transpose_output_0',TensorProto.FLOAT,[1,'steps',128]))
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(m.SerializeToString(),options,providers=['CPUExecutionProvider'])
