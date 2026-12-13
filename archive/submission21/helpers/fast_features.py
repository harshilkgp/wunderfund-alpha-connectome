"""Sparse causal encoder features without large FFT activation tensors."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from numba import njit
from submission14.helpers.spectral_features import FeatureState, advance


@njit(nogil=True)
def collect(x, rows, state, weights):
    state[2].fill(0)
    state[3].fill(0)
    result = np.empty((len(rows), 664), np.float32)
    pos = 0
    for step in range(len(x)):
        advance(x[step], step, *state, *weights)
        if pos < len(rows) and step == rows[pos]:
            result[pos, :96] = state[6]
            result[pos, 96:] = state[4]
            pos += 1
    return result


class FastEncoder:
    def __init__(self):
        root = Path(__file__).resolve().parents[2]
        s = FeatureState(root/'submission14/spectral_weights.npz')
        self.weights = s.weights
        self.state = (s.ema, s.square, s.sr, s.si, s.f, s.h, s.n, s.p,
                      s.y, s.m, s.latent, s.output)

    def extract(self, x, rows):
        return collect(x, rows, self.state, self.weights)


if __name__ == '__main__':
    import time, json, torch
    from threadpoolctl import threadpool_limits
    from submission14.helpers.core import Encoder, Reader
    threadpool_limits(1);torch.set_num_threads(2);torch.set_flush_denormal(True)
    x, _, _ = Reader('train').read(20)
    rows = np.arange(99,20000,157,dtype=np.int64)
    slow=Encoder();fast=FastEncoder()
    t=time.perf_counter();expected=slow.extract(x,rows);slow_s=time.perf_counter()-t
    actual=fast.extract(x,rows)
    err=float(abs(expected-actual).max())
    assert err<3e-4,err
    timing=[]
    for _ in range(3):
        t=time.perf_counter();fast.extract(x,rows);timing.append(time.perf_counter()-t)
    d=dict(max_feature_error=err,torch_seconds=slow_s,compiled_seconds=timing)
    path=Path(__file__).resolve().parents[2]/'runs/v21_quadratic/feature_probe.json'
    path.write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
