"""Shared, resumable five-candidate experiment. No test data or external weights."""
from pathlib import Path
import os, sys, json, time, hashlib, math

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
from torch import nn
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from submission8.helpers.evaluate import moments, score
from submission25.helpers.numeric import heaps, predict_selected

RUN = Path(__file__).resolve().parent
CACHE = ROOT / 'runs/v25_deep_residual/dense_fit'
FEATURES = ROOT / 'runs/v25_deep_residual/features'
PARENT_SHA = '9270e223cd8021530f46fc656ed92e6e86445a8147ee3e2f46d5a27540831e87'
NEW = np.array([.125, .25], np.float32)
FAMILIES = {'38': 'checkpoint_average', '39': 'direct_correlation',
            '40': 'regularized_broad_fit', '41': 'quadratic_hidden', '42': 'hidden_forest'}


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def event(phase, **extra):
    value = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra)
    write(RUN / 'status.json', value)
    print(json.dumps(value), flush=True)


def setup(threads=2):
    threadpool_limits(threads)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    import psutil
    process = psutil.Process()
    allowed = process.cpu_affinity()
    process.cpu_affinity([v for v in (0, 2, 4, 6, 8, 10) if v in allowed])


class Head(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.project = nn.Linear(922, 64)
        self.out = nn.Linear(128, 2)
        self.skip = nn.Linear(922, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q):
        h = torch.tanh(self.project(self.dropout(q)))
        return self.skip(q) + self.out(self.dropout(torch.cat((h, h.square()), -1)))


def parent():
    with np.load(ROOT / 'submission37/neural_weights.npz') as z:
        net = Head()
        mapping = {'project.weight': 'project', 'project.bias': 'bproject',
                   'out.weight': 'out', 'out.bias': 'bout',
                   'skip.weight': 'skip', 'skip.bias': 'bskip'}
        state = {k: torch.from_numpy(np.array(z[v], np.float32)) for k, v in mapping.items()}
        for k in ('project.weight', 'skip.weight'):
            state[k] = state[k][:, :922].contiguous()
        net.load_state_dict(state)
    return net.eval()


def evaluate_head(net, q):
    with torch.no_grad():
        x = torch.from_numpy(q.astype(np.float32) / 128)
        h = torch.tanh(net.project(x))
        raw = net.skip(x) + net.out(torch.cat((h, h.square()), -1))
    return raw.numpy(), h.numpy()


class Forecast:
    def __init__(self):
        self.net = parent()
        models = [lgb.Booster(model_file=str(ROOT / f'runs/v23_shallow_residual/target{k}.txt')) for k in (0, 1)]
        self.trees = heaps(models, 64)

    def pieces(self, d):
        raw, h = evaluate_head(self.net, d['q'])
        old = predict_selected(d['q'], d['linear'], *self.trees, np.array([64, 0], np.int64))
        fixed = d['base'].copy()
        fixed[:, 0] += np.float32(.75 * .25) * old[:, 0]
        ref = fixed + NEW * raw
        return ref.astype(np.float32), h, raw, fixed


def objective(y, pred, source):
    y = np.clip(y.astype(np.float64), -2, 2)
    pred = pred.astype(np.float64)
    w = source[:, None].astype(np.float64) * abs(y)
    clipped = np.clip(pred, -2, 2)
    total = w.sum(0)
    my = (w * y).sum(0) / total
    mp = (w * clipped).sum(0) / total
    vp = (w * (clipped - mp) ** 2).sum(0) / total
    cov = (w * (y - my) * (clipped - mp)).sum(0) / total
    beta = vp / cov
    bias = mp - beta * my
    active = (abs(pred) < 2).astype(np.float64)
    target = active / (active + .02) * (beta * y + bias - pred)
    weights = w * (active + .02)
    return target.astype(np.float32), weights.astype(np.float32), dict(beta=beta.tolist(), bias=bias.tolist())


def family_nets():
    nets = {}
    soups = {'average_234': (2, 3, 4), 'average_345': (3, 4, 5),
             'average_23': (2, 3), 'average_34': (3, 4)}
    for name, epochs in soups.items():
        states = [torch.load(ROOT / f'runs/v35_full64/joint_epoch_{e}.pt', map_location='cpu', weights_only=False)['ema'] for e in epochs]
        net = Head()
        net.load_state_dict({k: sum(s[k] for s in states) / len(states) for k in states[0]})
        nets[('38', name)] = net.eval()
    anchor = parent().state_dict()
    for family in ('39', '40'):
        for epoch in (1, 3, 6):
            path = RUN / f'{family}_epoch_{epoch}.pt'
            state = torch.load(path, map_location='cpu', weights_only=False)['ema']
            for factor in (.5, 1.):
                net = Head()
                net.load_state_dict({k: anchor[k] + factor * (state[k] - anchor[k]) for k in state})
                nets[(family, f'epoch{epoch}_factor{factor:g}')] = net.eval()
    return nets


def quadratic_weights():
    result = {}
    for ridge in (.1, 1., 10.):
        with np.load(RUN / f'41_ridge{ridge:g}.npz') as z:
            result[f'ridge{ridge:g}'] = {k: z[k] for k in z.files}
    return result


def hidden_quantize(h):
    return np.rint(np.column_stack((h, h * h)).astype(np.float32) * np.float32(1024)).astype(np.int16)


def quadratic_delta(h, w):
    p = np.empty((len(h), 2), np.float32)
    for k in (0, 1):
        p[:, k] = np.sum(h * (h @ w['matrix'][k].T), axis=1) + h @ w['linear'][k] + w['bias'][k]
    return p


def result(s):
    return dict(t0=float(s[0]), t1=float(s[1]), weighted_pearson=float(np.mean(s)))
