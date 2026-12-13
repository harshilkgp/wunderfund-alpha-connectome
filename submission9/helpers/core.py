"""Train the upper GRU through its own causal state, with the old readout fixed.

Unlike the earlier one-step probe, no teacher hidden state is substituted after
the start of a warmup window. Deployment uses the same recurrent equations.
"""
from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import lfilter

RUN = ROOT / 'runs/v9_recurrent'
SOURCE = ROOT / 'runs/selection_v4/submission4_compiled/weights.npz'
WARM = 1024
STEPS = 256


def source_weights():
    with np.load(SOURCE, allow_pickle=False) as d:
        return {k:d[k].copy() for k in d.files}


def reorder(a):
    return np.concatenate([a[128:256], a[:128], a[256:]], axis=0).copy()


class RecurrentModel(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        w = source_weights() if weights is None else weights
        self.upper = nn.GRU(128, 128, batch_first=True)
        with torch.no_grad():
            for name, value in [('weight_ih_l0',w['w1']),('weight_hh_l0',w['r1']),
                                ('bias_ih_l0',w['b1'][:384]),('bias_hh_l0',w['b1'][384:])]:
                getattr(self.upper, name).copy_(torch.from_numpy(reorder(value)))
        for name in ('base_w','base_b','head1','bias1','head2','bias2'):
            self.register_buffer(name, torch.from_numpy(w[name].copy()))
        # The 272 nonlinear state features are recomputed from the NEW state.
        dynamic = np.r_[np.arange(113,241), np.arange(481,625)]
        self.register_buffer('dynamic_coef',torch.from_numpy(w['coef'][:,dynamic].copy()))
        self.register_buffer('dynamic_head',torch.from_numpy(w['head0'][:,dynamic].copy()))

    def readout(self, hidden, fixed):
        a = fixed[...,66:74]
        base = F.linear(hidden,self.base_w,self.base_b)
        cross = (a.unsqueeze(-1)*base.unsqueeze(-2)).flatten(-2)
        dynamic = torch.cat((hidden,cross,hidden.square()),dim=-1)
        p = fixed[...,:2]+F.linear(dynamic,self.dynamic_coef)
        l0 = F.relu(fixed[...,2:66]+F.linear(dynamic,self.dynamic_head))
        l1 = F.relu(F.linear(l0,self.head1,self.bias1))
        return p+F.linear(l1,self.head2,self.bias2)

    def forward(self, lower, hidden, fixed):
        h, hidden = self.upper(lower,hidden)
        return self.readout(h,fixed),hidden

    def export_weights(self):
        w = source_weights()
        w['w1'] = reorder(self.upper.weight_ih_l0.detach().cpu().numpy())
        w['r1'] = reorder(self.upper.weight_hh_l0.detach().cpu().numpy())
        w['b1'] = np.r_[reorder(self.upper.bias_ih_l0.detach().cpu().numpy()),
                          reorder(self.upper.bias_hh_l0.detach().cpu().numpy())]
        w['powers'] = np.ones(2,np.float32)
        w['scales'] = np.ones(2,np.float32)
        return w


def fixed_features(x, weights=None):
    """Fold all frozen, non-GRU inputs into 2+64 activations plus eight a's."""
    w = source_weights() if weights is None else weights
    c = np.clip(x,-6,6).astype(np.float32)
    f = np.zeros((len(x),673),np.float32)
    f[:,0] = 1
    f[:,1:113] = c
    for i,span in enumerate((32,512)):
        alpha = 2/(span+1)
        ema,_ = lfilter([alpha],[1,-(1-alpha)],c,axis=0,
                        zi=((1-alpha)*c[:1]).astype(np.float64))
        f[:,241+112*i:353+112*i] = c-ema
    a = c[:,104:112]
    f[:,465:473] = a < -5
    f[:,473:481] = a*a
    projected = c @ w['projection'].T
    for i,span in enumerate((8,128,2048)):
        alpha = 2/(span+1)
        ema,_ = lfilter([alpha],[1,-(1-alpha)],projected,axis=0,
                        zi=((1-alpha)*projected[:1]).astype(np.float64))
        f[:,625+16*i:641+16*i] = projected-ema
    fixed = np.column_stack((f[:,:625] @ w['coef'].T,
                             f @ w['head0'].T+w['bias0'], a)).astype(np.float32)
    if not np.isfinite(fixed).all():
        raise ValueError('Nonfinite frozen readout features')
    return fixed


def upper_session(weights=None,layer=1):
    """Efficient full-sequence audit of the actual free-running upper GRU."""
    import onnxruntime as ort
    from onnx import helper, TensorProto, numpy_helper
    w = source_weights() if weights is None else weights
    graph = helper.make_graph([
        helper.make_node('GRU',['lower','w','r','b','','initial'],['hidden','final'],
                         hidden_size=128,linear_before_reset=1)
    ],'upper_causal_gru',[
        helper.make_tensor_value_info('lower',TensorProto.FLOAT,['steps',1,112 if layer==0 else 128]),
        helper.make_tensor_value_info('initial',TensorProto.FLOAT,[1,1,128])
    ],[
        helper.make_tensor_value_info('hidden',TensorProto.FLOAT,['steps',1,1,128]),
        helper.make_tensor_value_info('final',TensorProto.FLOAT,[1,1,128])
    ],[numpy_helper.from_array(w[f'w{layer}'][None],'w'),
       numpy_helper.from_array(w[f'r{layer}'][None],'r'),
       numpy_helper.from_array(w[f'b{layer}'][None],'b')])
    model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=8)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    opts.add_session_config_entry('session.set_denormal_as_zero','1')
    return ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])


def baseline_encoder():
    from submission3.helpers.refine_features import encoder
    return encoder()


def lower_encoder():
    return upper_session(layer=0)


def encode_lower(session,x):
    return session.run(['hidden'],{'lower':x[:,None],
                  'initial':np.zeros((1,1,128),np.float32)})[0][:,0,0].copy()


def encode(session,x):
    zeros = np.zeros((1,1,128),np.float32)
    h1,h0 = session.run(['/blocks.1/gru/Transpose_output_0',
                         '/blocks.0/gru/Squeeze_output_0'],
                        {'features':x[None],'hidden_0':zeros,'hidden_1':zeros})
    return h0[:,0].copy(),h1[0].copy()
