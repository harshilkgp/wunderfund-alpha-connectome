"""One selected submission; broader fitting and training-only distillation."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, time, math, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from runs.v38_42_batch.common import parent, Head, evaluate_head, Forecast, objective, write, result
from runs.v43_47_batch.common import RootForecast, all_moments
from submission23.helpers.core import fixed
from submission25.helpers.numeric import predict_selected
from submission8.helpers.evaluate import moments, score

RUN = Path(__file__).resolve().parent
CACHE = RUN / 'broad_fit'
FEATURES = ROOT / 'runs/v25_deep_residual/features'
OLD_CACHE = ROOT / 'runs/v25_deep_residual/dense_fit'
SCALE = np.array([.125, .25], np.float32)
PARENT_SHA = '69f301b5bfbcb3b179c5eeb0ccc111525082e1fa4227176335efba67d4a61229'


def event(phase, **extra):
    d = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra)
    write(RUN / 'status.json', d)
    print(json.dumps(d), flush=True)


def setup(threads=4):
    threadpool_limits(threads)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)


def data():
    return {k: np.load(CACHE / f'{k}.npy', mmap_mode='r')
            for k in ('q', 'y', 'source', 'reference', 'fixed')}


def close(data):
    for a in data.values():
        if hasattr(a, '_mmap') and a._mmap is not None:
            a._mmap.close()


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(922, 256)
        self.norm = nn.LayerNorm(256)
        self.hidden = nn.Linear(256, 128)
        self.out = nn.Linear(128, 2)
        self.skip = nn.Linear(922, 2)
        self.dropout = nn.Dropout(.15)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, q):
        h = torch.nn.functional.silu(self.norm(self.project(self.dropout(q))))
        h = torch.nn.functional.silu(self.hidden(self.dropout(h)))
        return .25 * (self.out(self.dropout(h)) + self.skip(q))


def fixed_and_reference(d, forecast=None):
    forecast = forecast or RootForecast()
    ref, _, _ = forecast.predict(d)
    _, _, _, base = forecast.neural.pieces(d)
    return base, ref


def load_student(path, factor=1.):
    net = parent()
    anchor = net.state_dict()
    s = torch.load(path, map_location='cpu', weights_only=False)['ema']
    net.load_state_dict({k: anchor[k] + factor * (s[k] - anchor[k]) for k in s})
    return net.eval()


def student_prediction(net, d):
    raw, h = evaluate_head(net, d['q'])
    if 'fixed' not in d:
        old = Forecast()
        _, _, _, base = old.pieces(d)
    else:
        base = d['fixed']
    return (base + SCALE * raw).astype(np.float32), h
