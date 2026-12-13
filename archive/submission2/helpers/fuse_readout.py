"""Embed causal feature updates and fitted coefficients in the ONNX graph."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def fuse(source, destination, coef):
    model=onnx.load(source)
    g=model.graph
    # The callback always runs exactly one row and one sequence. In this shape
    # GRU Y_h is the same state as transposing/squeezing the full Y output.
    # Reuse Y_h directly and omit Y to avoid redundant graph work per call.
    kept=[]
    hidden='/blocks.1/gru/Transpose_output_0'
    for original in g.node:
        if original.op_type=='GRU':
            original.input[0]='features' if len(kept)==0 else 'next_hidden_0'
            original.output[0]=''
            kept.append(original)
        elif original.name.startswith('/reg_head/'):
            for i,name in enumerate(original.input):
                if name==hidden:
                    original.input[i]='next_hidden_1'
            kept.append(original)
    del g.node[:]
    g.node.extend(kept)
    for node in g.node:
        for i,name in enumerate(node.output):
            if name=='prediction': node.output[i]='base_prediction'
    def const(name,value,dtype=np.float32):
        g.initializer.append(numpy_helper.from_array(np.asarray(value,dtype=dtype),name))
        return name
    def node(op,inputs,output,**attrs):
        g.node.append(helper.make_node(op,inputs,[output],**attrs))
        return output
    const('clip_min',-6)
    const('clip_max',6)
    node('Clip',['features','clip_min','clip_max'],'clipped_features')
    g.input.append(helper.make_tensor_value_info('ema',TensorProto.FLOAT,[2,1,112]))
    const('alphas',np.array([2.0/33,2.0/513]).reshape(2,1,1))
    node('Sub',['clipped_features','ema'],'ema_delta')
    node('Mul',['ema_delta','alphas'],'ema_update')
    node('Add',['ema','ema_update'],'next_ema')
    node('Sub',['clipped_features','next_ema'],'deviations_3d')
    const('deviation_shape',[1,1,224],np.int64)
    node('Reshape',['deviations_3d','deviation_shape'],'deviations')
    const('slice_start',[104],np.int64)
    const('slice_end',[112],np.int64)
    const('slice_axis',[2],np.int64)
    node('Slice',['clipped_features','slice_start','slice_end','slice_axis'],'additional')
    const('threshold',-5)
    node('Less',['additional','threshold'],'low_flags')
    node('Cast',['low_flags'],'low_float',to=TensorProto.FLOAT)
    node('Mul',['additional','additional'],'additional_squared')
    const('axis_3',[3],np.int64)
    const('axis_2',[2],np.int64)
    node('Unsqueeze',['additional','axis_3'],'a_expanded')
    node('Unsqueeze',['base_prediction','axis_2'],'base_expanded')
    node('Mul',['a_expanded','base_expanded'],'interactions_4d')
    const('interaction_shape',[1,1,16],np.int64)
    node('Reshape',['interactions_4d','interaction_shape'],'interactions')
    hidden='next_hidden_1'
    node('Mul',[hidden,hidden],'hidden_squared')
    const('ones',np.ones((1,1,1),np.float32))
    node('Concat',['ones','clipped_features',hidden,'deviations',
                   'low_float','additional_squared','interactions','hidden_squared'],
         'readout_features',axis=2)
    const('trained_readout',coef)
    node('MatMul',['readout_features','trained_readout'],'prediction')
    g.output.append(helper.make_tensor_value_info('next_ema',TensorProto.FLOAT,[2,1,112]))
    onnx.checker.check_model(model)
    onnx.save(model,destination)
