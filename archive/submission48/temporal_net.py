from fast_activations import fast_sigmoid, fast_tanh
"""CPU-only streaming implementation of the new gated temporal network."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

@njit(inline='always')
def layer_norm(h, gamma, beta, out):
    mean = 0.0
    for j in range(len(h)):
        mean += h[j]
    mean /= len(h)
    var = 0.0
    for j in range(len(h)):
        var += (h[j] - mean) ** 2
    inverse = 1 / np.sqrt(var / len(h) + 1e-05)
    for j in range(len(h)):
        out[j] = (h[j] - mean) * inverse * gamma[j] + beta[j]

@njit(inline='always', fastmath={'contract', 'reassoc'})
def advance(x, step, ema, history, f, h, n, joint, q, out, mean, std, embed, bembed, conv, bconv, lnw, lnb, head, bhead, skip, bskip, scales, powers, dilations, offsets):
    for j in range(112):
        v = min(max(x[j], np.float32(-6)), np.float32(6))
        if step == 0:
            ema[0, j] = v
            ema[1, j] = v
        f[j] = min(max((v - mean[j]) / std[j], np.float32(-8)), np.float32(8))
        if abs(f[j]) < np.float32(1e-30):
            f[j] = np.float32(0)
        for s in range(2):
            alpha = 2.0 / (17 if s == 0 else 257)
            ema[s, j] = alpha * v + (1 - alpha) * ema[s, j]
            if abs(ema[s, j]) < 1e-100:
                ema[s, j] = 0.0
            f[112 + 112 * s + j] = min(max((v - ema[s, j]) / std[j], -8.0), 8.0)
            if abs(f[112 + 112 * s + j]) < np.float32(1e-30):
                f[112 + 112 * s + j] = np.float32(0)
    for j in range(8):
        f[336 + j] = x[104 + j] < -5
    np.dot(embed, f, h)
    for j in range(len(h)):
        h[j] = max(h[j] + bembed[j], np.float32(0))
    channels = len(h)
    for layer in range(len(dilations)):
        layer_norm(h, lnw[layer], lnb[layer], n)
        index = offsets[layer] + step % dilations[layer]
        joint[:channels] = history[index]
        joint[channels:] = n
        history[index] = n
        np.dot(conv[layer], joint, q)
        for j in range(channels):
            a = q[j] + bconv[layer, j]
            b = q[channels + j] + bconv[layer, channels + j]
            gate = fast_sigmoid(b)
            h[j] += np.float32(0.5) * fast_tanh(a) * gate
    layer_norm(h, lnw[len(dilations)], lnb[len(dilations)], n)
    for k in range(2):
        value = np.float64(bhead[k]) + np.float64(bskip[k])
        for j in range(channels):
            value += np.float64(head[k, j]) * n[j]
        for j in range(len(f)):
            value += np.float64(skip[k, j]) * f[j]
        out[k] = scales[k] * np.sign(value) * abs(value) ** powers[k]

class PredictionModel:

    def __init__(self, weights_path=None):
        self.limits = threadpool_limits(limits=1, user_api='blas')
        path = Path(weights_path) if weights_path else Path(__file__).with_name('weights.npz')
        names = ('mean', 'std', 'embed', 'bembed', 'conv', 'bconv', 'lnw', 'lnb', 'head', 'bhead', 'skip', 'bskip', 'scales', 'powers', 'dilations', 'offsets')
        with np.load(path, allow_pickle=False) as p:
            weights = [np.ascontiguousarray(p[name]) for name in names]
        weights[2] = np.asfortranarray(weights[2])
        weights[4] = tuple((np.asfortranarray(a) for a in weights[4]))
        self.weights = tuple(weights)
        c = self.weights[2].shape[0]
        d = self.weights[-2]
        self.ema = np.zeros((2, 112), np.float64)
        self.history = np.zeros((int(d.sum()), c), np.float32)
        self.f = np.zeros(344, np.float32)
        self.h = np.zeros(c, np.float32)
        self.n = np.zeros(c, np.float32)
        self.joint = np.zeros(c * 2, np.float32)
        self.q = np.zeros(c * 2, np.float32)
        self.output = np.zeros(2, np.float32)
        self.seq = None
        self.step = -1

    def predict(self, point):
        step = int(point.step_in_seq)
        x = np.asarray(point.state, dtype=np.float32)
        if x.shape != (112,):
            raise ValueError('Expected 112 features')
        if point.seq_ix != self.seq:
            if step != 0:
                raise ValueError('Sequence must begin at zero')
            self.seq = point.seq_ix
            self.step = -1
            self.history.fill(0)
        if step != self.step + 1:
            raise ValueError('Rows must be sequential')
        self.step = step
        advance(x, step, self.ema, self.history, self.f, self.h, self.n, self.joint, self.q, self.output, *self.weights)
        return self.output.copy() if point.need_prediction else None

@njit(inline='always', fastmath={'contract', 'reassoc'})
def fused_advance(x, step, state, weights):
    ema, history, f, h, n, joint, q, out = state
    mean, std, embed, bembed, conv, bconv, lnw, lnb, head, bhead, skip, bskip, scales, powers, dilations, offsets = weights
    for j in range(112):
        v = min(max(x[j], np.float32(-6)), np.float32(6))
        if step == 0:
            ema[0, j] = v
            ema[1, j] = v
        f[j] = min(max((v - mean[j]) / std[j], np.float32(-8)), np.float32(8))
        if abs(f[j]) < np.float32(1e-30):
            f[j] = np.float32(0)
        for s in range(2):
            alpha = 2.0 / (17 if s == 0 else 257)
            ema[s, j] = alpha * v + (1 - alpha) * ema[s, j]
            if abs(ema[s, j]) < 1e-100:
                ema[s, j] = 0.0
            f[112 + 112 * s + j] = min(max((v - ema[s, j]) / std[j], -8.0), 8.0)
            if abs(f[112 + 112 * s + j]) < np.float32(1e-30):
                f[112 + 112 * s + j] = np.float32(0)
    for j in range(8):
        f[336 + j] = x[104 + j] < -5
    np.dot(embed, f, h)
    for j in range(len(h)):
        h[j] = max(h[j] + bembed[j], np.float32(0))
    channels = len(h)
    for layer in range(len(dilations)):
        layer_norm(h, lnw[layer], lnb[layer], n)
        index = offsets[layer] + step % dilations[layer]
        joint[:channels] = history[index]
        joint[channels:] = n
        history[index] = n
        np.dot(conv[layer], joint, q)
        for j in range(channels):
            a = q[j] + bconv[layer, j]
            b = q[channels + j] + bconv[layer, channels + j]
            gate = fast_sigmoid(b)
            h[j] += np.float32(0.5) * fast_tanh(a) * gate
    layer_norm(h, lnw[len(dilations)], lnb[len(dilations)], n)
    for k in range(2):
        value = np.float64(bhead[k]) + np.float64(bskip[k])
        for j in range(channels):
            value += np.float64(head[k, j]) * n[j]
        for j in range(len(f)):
            value += np.float64(skip[k, j]) * f[j]
        out[k] = scales[k] * np.sign(value) * abs(value) ** powers[k]
