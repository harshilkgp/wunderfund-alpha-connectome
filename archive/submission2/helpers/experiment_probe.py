"""Measure full-sequence inference before selecting a feasible experiment."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import time
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS

m = onnx.load(_PROJECT_ROOT/'baseline/baseline.onnx')
m.graph.input[0].type.tensor_type.shape.dim[1].dim_param = 'steps'
m.graph.output[0].type.tensor_type.shape.dim[1].dim_param = 'steps'
m.graph.output.append(helper.make_tensor_value_info(
    '/blocks.1/gru/Transpose_output_0', TensorProto.FLOAT, [1, 'steps', 128]))
o = ort.SessionOptions()
o.intra_op_num_threads = 1
o.inter_op_num_threads = 1
s = ort.InferenceSession(m.SerializeToString(), sess_options=o, providers=['CPUExecutionProvider'])
pf = pq.ParquetFile(_PROJECT_ROOT/'datasets/train.parquet')
for i in range(3):
    start = time.perf_counter()
    t = pf.read_row_group(i, columns=FEATURE_COLUMNS, use_threads=False)
    x = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype('float32')
    read_s = time.perf_counter() - start
    start = time.perf_counter()
    out = s.run(None, {'features': x[None], 'hidden_0': np.zeros((1,1,128),np.float32),
                      'hidden_1': np.zeros((1,1,128),np.float32)})
    print({'group':i, 'read_seconds':read_s, 'inference_seconds':time.perf_counter()-start,
           'outputs':[a.shape for a in out]}, flush=True)
