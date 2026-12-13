from fast_activations import fast_sigmoid, fast_tanh
"""Every-event nonlinear correction with multi-rate spectral memory and GRU/CNN."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from numba import njit, typeof
from numba.experimental import jitclass
from backbone import PredictionModel as BaseModel, combine
from spectral_net import PredictionModel as SpectralModel, advance as spectral_advance
from legacy_gru import advance as gru_advance
from temporal_net import advance as cnn_advance
NAMES = ('current', 'bcurrent', 'memory', 'bmemory', 'product', 'mix', 'bmix', 'out', 'bout', 'skip', 'bskip', 'alpha', 'scales', 'powers')

@njit(inline='always')
def head_advance(n, f, base, state, current, bcurrent, memory, bmemory, product, mix, bmix, out, bout, skip, bskip, alpha, scales, powers, result):
    context, c, m, p, joint, h, s, o = state
    context[:96] = n
    context[96:] = f
    np.dot(current, f, c)
    np.dot(memory, n, m)
    for k in range(len(c)):
        c[k] = max(c[k] + bcurrent[k], np.float32(0))
    for k in range(len(m)):
        m[k] = fast_tanh(m[k] + bmemory[k])
    np.dot(product, c, p)
    for k in range(len(p)):
        p[k] *= m[k]
    joint[:32] = c
    joint[32:48] = m
    joint[48:64] = p
    np.dot(mix, joint, h)
    for k in range(len(h)):
        h[k] = max(h[k] + bmix[k], np.float32(0))
    np.dot(out, h, o)
    np.dot(skip, context, s)
    for k in range(2):
        delta = o[k] + bout[k] + (s[k] + bskip[k])
        raw = np.float32(base[k] + alpha[k] * delta)
        result[k] = scales[k] * np.sign(raw) * abs(raw) ** powers[k]

@njit(inline='always')
def advance(x, step, cnn, cweights, gru, gweights, spectral, sweights, base, pweights, head, weights, result):
    cnn_advance(x, step, *cnn, *cweights)
    gru_advance(x, *gru, *gweights)
    spectral_advance(x, step, *spectral, *sweights)
    combine(cnn[7], gru[5], *pweights, base)
    head_advance(spectral[6], spectral[4], base, head, *weights, result)
_CLASSES = {}

def create_kernel(values):
    fields = ('cnn', 'cweights', 'gru', 'gweights', 'spectral', 'sweights', 'base', 'pweights', 'head', 'weights', 'result')
    signature = tuple((typeof(v) for v in values))
    if signature not in _CLASSES:

        @jitclass(list(zip(fields, signature)))
        class Kernel:

            def __init__(self, cnn, cweights, gru, gweights, spectral, sweights, base, pweights, head, weights, result):
                self.cnn = cnn
                self.cweights = cweights
                self.gru = gru
                self.gweights = gweights
                self.spectral = spectral
                self.sweights = sweights
                self.base = base
                self.pweights = pweights
                self.head = head
                self.weights = weights
                self.result = result

            def advance(self, x, step):
                advance(x, step, self.cnn, self.cweights, self.gru, self.gweights, self.spectral, self.sweights, self.base, self.pweights, self.head, self.weights, self.result)
        _CLASSES[signature] = Kernel
    return _CLASSES[signature](*values)

class PredictionModel:

    def __init__(self, build_kernel=True):
        root = Path(__file__).resolve().parent
        self.base = BaseModel()
        self.spectral = SpectralModel(root / 'spectral_weights.npz')
        self.seq = None
        self.step = -1
        with np.load(root / 'fast_head.npz', allow_pickle=False) as z:
            weights = [np.ascontiguousarray(z[k], np.float32) for k in NAMES]
        for i in (0, 4, 5, 7):
            weights[i] = np.asfortranarray(weights[i])
        self.weights = tuple(weights)
        self.output = np.zeros(2, np.float32)
        self.hstate = tuple((np.zeros(n, np.float32) for n in (664, 32, 16, 16, 64, 16, 2, 2)))
        c = self.base.new
        g = self.base.old
        s = self.spectral
        self.cstate = (c.ema, c.history, c.f, c.h, c.n, c.joint, c.q, c.output)
        self.gstate = (g.h0, g.h1, g.ema, g.extra, g.f, g.output, *g.buffers)
        self.sstate = (s.ema, s.square, s.sr, s.si, s.f, s.h, s.n, s.p, s.y, s.m, s.latent, s.output)
        if build_kernel:
            self.kernel = create_kernel((self.cstate, c.weights, self.gstate, g.weights, self.sstate, s.weights, self.base.output, self.base.weights, self.hstate, self.weights, self.output))

    def predict(self, point):
        x = np.asarray(point.state, dtype=np.float32)
        step = int(point.step_in_seq)
        if x.shape != (112,):
            raise ValueError('Expected112features')
        if point.seq_ix != self.seq:
            if step != 0:
                raise ValueError('Sequence must begin at zero')
            self.seq = point.seq_ix
            self.step = -1
            self.base.new.history.fill(0)
            g = self.base.old
            g.h0.fill(0)
            g.h1.fill(0)
            g.ema[:] = np.clip(x, -6, 6)
            g.extra[:] = g.weights[8] @ g.ema[0]
            self.spectral.sr.fill(0)
            self.spectral.si.fill(0)
        if step != self.step + 1:
            raise ValueError('Rows must arrive sequentially')
        self.step = step
        self.kernel.advance(x, step)
        return self.output.copy() if point.need_prediction else None
