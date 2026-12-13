"""Five shallow-tree descendants of the confirmed submission42."""
from pathlib import Path
import sys, os, json, time, math, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from runs.v38_42_batch.common import (Forecast as NeuralForecast, hidden_quantize,
    objective, setup, write, moments, score, result)

RUN = Path(__file__).resolve().parent
OLD = ROOT / 'runs/v38_42_batch'
CACHE = ROOT / 'runs/v25_deep_residual/dense_fit'
FEATURES = ROOT / 'runs/v25_deep_residual/features'
PARENT_SHA = '69f301b5bfbcb3b179c5eeb0ccc111525082e1fa4227176335efba67d4a61229'
FAMILIES = {'43': 'Further shallow boosting', '44': 'Hidden and original state features',
            '45': 'Bagged shallow corrections', '46': 'Forecast-conditioned trees',
            '47': 'Regularized leaf refitting'}
BLENDS = (.0625, .125, .25, .5)


def event(phase, **extra):
    value = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra)
    write(RUN / 'status.json', value)
    print(json.dumps(value), flush=True)


def root_models():
    return [lgb.Booster(model_file=str(OLD / f'42_target{k}.txt')) for k in (0, 1)]


def feature_matrix(mode, hidden_q, q, reference, base37, raw_indices):
    if mode == 'mixed':
        return np.column_stack((hidden_q, q[:, raw_indices].astype(np.int16) * 8)).astype(np.int16)
    if mode == 'forecast':
        extra = np.column_stack((reference, abs(reference), reference - base37))
        return np.column_stack((hidden_q, np.rint(np.clip(extra, -8, 8) * np.float32(1024)).astype(np.int16)))
    return hidden_q


class RootForecast:
    def __init__(self):
        self.neural = NeuralForecast()
        self.models = root_models()
    def predict(self, d):
        base37, h, _, _ = self.neural.pieces(d)
        hq = hidden_quantize(h)
        f = hq.astype(np.float32) / 1024
        delta = np.column_stack([m.predict(f, num_iteration=32, num_threads=1) for m in self.models]).astype(np.float32)
        return (base37 + np.float32(.125) * delta).astype(np.float32), base37, hq


def heaps(models, count=32, scale=1.):
    features = np.zeros((2, count, 7), np.float32)
    thresholds = np.zeros_like(features)
    leaves = np.zeros((2, count, 8), np.float64)
    indices = np.zeros((2, count, 8), np.int16)
    for k, model in enumerate(models):
        trees = model.dump_model(num_iteration=count)['tree_info']
        assert len(trees) == count
        for t, tree in enumerate(trees):
            def add(node, i, depth):
                if depth == 3:
                    assert 'leaf_value' in node
                    leaves[k, t, i - 7] = scale * node['leaf_value']
                    indices[k, t, i - 7] = node.get('leaf_index', 0)
                elif 'leaf_value' in node:
                    add(node, 2 * i + 1, depth + 1)
                    add(node, 2 * i + 2, depth + 1)
                else:
                    assert node['decision_type'] == '<='
                    features[k, t, i] = node['split_feature']
                    thresholds[k, t, i] = math.floor(float(node['threshold']) * 1024)
                    add(node['left_child'], 2 * i + 1, depth + 1)
                    add(node['right_child'], 2 * i + 2, depth + 1)
            add(tree['tree_structure'], 0, 0)
    return features, thresholds, leaves, indices


def all_moments(y, predictions):
    y = np.clip(y, -2, 2).astype(np.float64)
    p = np.clip(np.asarray(predictions), -2, 2).astype(np.float64)
    w = abs(y)
    shape = (len(p), 2)
    return np.stack((np.broadcast_to(w.sum(0), shape),
        np.broadcast_to((w * y).sum(0), shape), np.broadcast_to((w * y * y).sum(0), shape),
        (w * p).sum(1), (w * p * p).sum(1), (w * y * p).sum(1)), axis=-1)
