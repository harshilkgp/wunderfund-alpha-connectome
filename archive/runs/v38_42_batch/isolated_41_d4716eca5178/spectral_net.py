from fast_activations import fast_sigmoid, fast_tanh
"""Internal causal memory features; the obsolete scalar readout is omitted."""
from pathlib import Path
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
NAMES = ('mean', 'std', 'embed', 'bembed', 'lnw', 'lnb', 'project', 'bproject', 'ar', 'ai', 'b', 'cr', 'ci', 'direct', 'mix', 'bmix', 'head', 'bhead', 'skip', 'bskip', 'scales', 'powers', 'stride')

@njit
def layer_norm(x, w, b, out):
    mean = 0.0
    for j in range(len(x)):
        mean += x[j]
    mean /= len(x)
    var = 0.0
    for j in range(len(x)):
        var += (x[j] - mean) ** 2
    scale = 1 / np.sqrt(var / len(x) + 1e-05)
    for j in range(len(x)):
        out[j] = (x[j] - mean) * scale * w[j] + b[j]

@njit(fastmath={'contract', 'reassoc'})
def advance(x, step, ema, square, sr, si, f, h, n, p, y, m, latent, out, mean, std, embed, bembed, lnw, lnb, project, bproject, ar, ai, b, cr, ci, direct, mix, bmix, head, bhead, skip, bskip, scales, powers, stride):
    for j in range(112):
        v = min(max(x[j], np.float32(-6)), np.float32(6))
        if step == 0:
            for s in range(4):
                ema[s, j] = v
            square[j] = np.float64(np.float32(v * v))
        f[j] = min(max((v - mean[j]) / std[j], np.float32(-8)), np.float32(8))
        for s in range(4):
            alpha = 2.0 / (9 if s == 0 else 129 if s == 1 else 2049 if s == 2 else 257)
            ema[s, j] = alpha * v + (1 - alpha) * ema[s, j]
            if abs(ema[s, j]) < 1e-100:
                ema[s, j] = 0.0
            if s < 3:
                f[112 + 112 * s + j] = min(max((v - ema[s, j]) / std[j], -8.0), 8.0)
        vv = np.float32(v * v)
        square[j] = 2.0 / 257 * vv + 255.0 / 257 * square[j]
        if abs(square[j]) < 1e-100:
            square[j] = 0.0
        variance = max(square[j] - ema[3, j] * ema[3, j], 0.0)
        floor = (0.2 * std[j]) ** 2
        f[448 + j] = min(max((v - ema[3, j]) / np.sqrt(variance + floor), -8.0), 8.0)
        for s in range(5):
            index = 112 * s + j
            if abs(f[index]) < np.float32(1e-30):
                f[index] = 0.0
    for j in range(8):
        f[560 + j] = x[104 + j] < -5
    channels = len(h)
    if step % stride[0] == 0:
        np.dot(embed, f, h)
        for j in range(len(h)):
            h[j] = max(h[j] + bembed[j], np.float32(0))
        for layer in range(len(project)):
            layer_norm(h, lnw[layer], lnb[layer], n)
            np.dot(project[layer], n, p)
            for j in range(channels):
                u = fast_tanh(p[j] + bproject[layer, j])
                gate = fast_sigmoid(p[channels + j] + bproject[layer, channels + j])
                value = np.float64(direct[layer, j]) * u
                for mode in range(8):
                    oldr = sr[layer, j, mode]
                    oldi = si[layer, j, mode]
                    rr = ar[layer, j, mode] * oldr - ai[layer, j, mode] * oldi + b[layer, j, mode] * u
                    ii = ar[layer, j, mode] * oldi + ai[layer, j, mode] * oldr
                    if abs(rr) < 1e-30:
                        rr = 0.0
                    if abs(ii) < 1e-30:
                        ii = 0.0
                    sr[layer, j, mode] = rr
                    si[layer, j, mode] = ii
                    value += 2 * (cr[layer, j, mode] * rr - ci[layer, j, mode] * ii)
                y[j] = fast_tanh(np.float32(value)) * gate
            np.dot(mix[layer], y, m)
            for j in range(channels):
                h[j] += np.float32(0.5) * (m[j] + bmix[layer, j])
        layer_norm(h, lnw[len(project)], lnb[len(project)], n)

class FeatureState:

    def __init__(self, weights_path):
        self.limits = threadpool_limits(limits=1, user_api='blas')
        with np.load(Path(weights_path), allow_pickle=False) as z:
            weights = [np.ascontiguousarray(z[k]) for k in NAMES]
        weights[2] = np.asfortranarray(weights[2])
        for index in (6, 14):
            weights[index] = tuple((np.asfortranarray(a) for a in weights[index]))
        self.weights = tuple(weights)
        layers, channels, modes = self.weights[8].shape
        assert modes == 8
        self.ema = np.zeros((4, 112), np.float64)
        self.square = np.zeros(112, np.float64)
        self.sr = np.zeros((layers, channels, modes), np.float64)
        self.si = np.zeros_like(self.sr)
        self.f = np.zeros(568, np.float32)
        self.h = np.zeros(channels, np.float32)
        self.n = np.zeros_like(self.h)
        self.p = np.zeros(channels * 2, np.float32)
        self.y = np.zeros_like(self.h)
        self.m = np.zeros_like(self.h)
        self.latent = np.zeros(2, np.float32)
        self.output = np.zeros(2, np.float32)
PredictionModel = FeatureState

@njit(fastmath={'contract', 'reassoc'})
def fused_advance(x, step, state, weights):
    ema, square, sr, si, f, h, n, p, y, m, latent, out = state
    mean, std, embed, bembed, lnw, lnb, project, bproject, ar, ai, b, cr, ci, direct, mix, bmix, head, bhead, skip, bskip, scales, powers, stride = weights
    for j in range(112):
        v = min(max(x[j], np.float32(-6)), np.float32(6))
        if step == 0:
            for s in range(4):
                ema[s, j] = v
            square[j] = np.float64(np.float32(v * v))
        f[j] = min(max((v - mean[j]) / std[j], np.float32(-8)), np.float32(8))
        for s in range(4):
            alpha = 2.0 / (9 if s == 0 else 129 if s == 1 else 2049 if s == 2 else 257)
            ema[s, j] = alpha * v + (1 - alpha) * ema[s, j]
            if abs(ema[s, j]) < 1e-100:
                ema[s, j] = 0.0
            if s < 3:
                f[112 + 112 * s + j] = min(max((v - ema[s, j]) / std[j], -8.0), 8.0)
        vv = np.float32(v * v)
        square[j] = 2.0 / 257 * vv + 255.0 / 257 * square[j]
        if abs(square[j]) < 1e-100:
            square[j] = 0.0
        variance = max(square[j] - ema[3, j] * ema[3, j], 0.0)
        floor = (0.2 * std[j]) ** 2
        f[448 + j] = min(max((v - ema[3, j]) / np.sqrt(variance + floor), -8.0), 8.0)
        for s in range(5):
            index = 112 * s + j
            if abs(f[index]) < np.float32(1e-30):
                f[index] = 0.0
    for j in range(8):
        f[560 + j] = x[104 + j] < -5
    channels = len(h)
    if step % stride[0] == 0:
        np.dot(embed, f, h)
        for j in range(len(h)):
            h[j] = max(h[j] + bembed[j], np.float32(0))
        for layer in range(len(project)):
            layer_norm(h, lnw[layer], lnb[layer], n)
            np.dot(project[layer], n, p)
            for j in range(channels):
                u = fast_tanh(p[j] + bproject[layer, j])
                gate = fast_sigmoid(p[channels + j] + bproject[layer, channels + j])
                value = np.float64(direct[layer, j]) * u
                for mode in range(8):
                    oldr = sr[layer, j, mode]
                    oldi = si[layer, j, mode]
                    rr = ar[layer, j, mode] * oldr - ai[layer, j, mode] * oldi + b[layer, j, mode] * u
                    ii = ar[layer, j, mode] * oldi + ai[layer, j, mode] * oldr
                    if abs(rr) < 1e-30:
                        rr = 0.0
                    if abs(ii) < 1e-30:
                        ii = 0.0
                    sr[layer, j, mode] = rr
                    si[layer, j, mode] = ii
                    value += 2 * (cr[layer, j, mode] * rr - ci[layer, j, mode] * ii)
                y[j] = fast_tanh(np.float32(value)) * gate
            np.dot(mix[layer], y, m)
            for j in range(channels):
                h[j] += np.float32(0.5) * (m[j] + bmix[layer, j])
        layer_norm(h, lnw[len(project)], lnb[len(project)], n)
