"""Larger, regularized residual forests with a validation-domain alternative."""
from pathlib import Path
import os
import sys
import json
import time
import hashlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import lightgbm as lgb
from submission23.helpers.core import fixed, quantize, DATA, OLD, DIM
from submission22.helpers.core import pack, atomic_replace
from submission8.helpers.evaluate import moments, score

RUN = ROOT / 'runs/v25_deep_residual'
RUN.mkdir(parents=True, exist_ok=True)
BLENDS = (0., .125, .25, .5, .75, 1.)
CHECKPOINTS = (64, 128, 256, 512)
FAMILIES = ('broad', 'domain', 'interactions', 'scored')


def event(phase, **extra):
    d = dict(phase=phase, pid=os.getpid(),
             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra)
    p = RUN / 'status.json'
    tmp = p.with_name(f'status.{os.getpid()}.tmp.json')
    tmp.write_text(json.dumps(d, indent=2))
    atomic_replace(tmp, p, False)
    print(json.dumps(d), flush=True)


def packed_cache(indices):
    q = np.load(DATA / 'train_cache/x.npy', mmap_mode='r')
    h = np.load(OLD / 'train_cache/hidden.npy', mmap_mode='r')
    b = np.load(OLD / 'train_cache/base.npy', mmap_mode='r')
    result = pack(np.array(q[indices], np.float32),
                  np.array(h[indices], np.float32), np.array(b[indices], np.float32))
    for a in (q, h, b):
        a._mmap.close()
    return result


def prediction(features, models, trees, alpha):
    mean, std, coef = fixed()
    z = np.clip((features - mean) / std, -8, 8)
    linear = (z @ coef[:, :DIM].T + coef[:, DIM]).astype(np.float32)
    q = quantize(z)
    tree = np.column_stack([m.predict(q, num_iteration=trees, num_threads=1)
                            for m in models])
    return features[:, -2:] + np.asarray(alpha, np.float32) * (linear + tree).astype(np.float32)


def load_models(family):
    return [lgb.Booster(model_file=str(RUN / f'{family}_target{k}.txt')) for k in (0, 1)]


def models_for(config):
    families=config.get('target_families',[config['family']]*2)
    return [lgb.Booster(model_file=str(RUN/f'{families[k]}_target{k}.txt')) for k in (0,1)]
