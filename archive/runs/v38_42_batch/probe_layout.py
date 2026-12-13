"""Measure equivalent small matrix storage after an initial runtime failure."""
from pathlib import Path
import os, time, json
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
import psutil
ROOT = Path(__file__).resolve().parents[2]
threadpool_limits(1)
p = psutil.Process()
p.cpu_affinity([0 if 0 in p.cpu_affinity() else p.cpu_affinity()[0]])


@njit
def run(a, x, out, repeats):
    for i in range(repeats):
        np.dot(a, x, out)


result = {}
for name, path, key in (('neural_skip', 'submission39/neural_weights.npz', 'skip'),
                         ('neural_out', 'submission39/neural_weights.npz', 'out'),
                         ('parent_linear', 'submission39/tree_weights.npz', 'linear'),
                         ('head_current', 'submission39/fast_head.npz', 'current'),
                         ('head_memory', 'submission39/fast_head.npz', 'memory'),
                         ('head_product', 'submission39/fast_head.npz', 'product'),
                         ('head_mix', 'submission39/fast_head.npz', 'mix'),
                         ('head_out', 'submission39/fast_head.npz', 'out'),
                         ('head_skip', 'submission39/fast_head.npz', 'skip'),
                         ('gru_w0', 'submission39/legacy_weights.npz', 'w0'),
                         ('gru_r0', 'submission39/legacy_weights.npz', 'r0'),
                         ('gru_w1', 'submission39/legacy_weights.npz', 'w1'),
                         ('gru_r1', 'submission39/legacy_weights.npz', 'r1'),
                         ('gru_head0', 'submission39/legacy_weights.npz', 'head0'),
                         ('gru_head1', 'submission39/legacy_weights.npz', 'head1'),
                         ('gru_projection', 'submission39/legacy_weights.npz', 'projection')):
    with np.load(ROOT / path) as z:
        weight = z[key]
    x = np.random.default_rng(420100).normal(size=weight.shape[1]).astype(np.float32)
    arrays = dict(C=np.ascontiguousarray(weight), F=np.asfortranarray(weight))
    outputs = {k: np.zeros(weight.shape[0], np.float32) for k in arrays}
    times = {k: [] for k in arrays}
    for k, a in arrays.items():
        run(a, x, outputs[k], 200)
    for repeat in range(5):
        for k in (('F', 'C') if repeat % 2 else ('C', 'F')):
            begin = time.perf_counter()
            run(arrays[k], x, outputs[k], 40000)
            times[k].append((time.perf_counter() - begin) / 40000 * 1e6)
    result[name] = dict(shape=list(weight.shape), microseconds=times,
        median_us={k: float(np.median(v)) for k, v in times.items()},
        max_arithmetic_difference=float(abs(outputs['C'] - outputs['F']).max()))
path = Path(__file__).with_name('layout_probe.json')
path.write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
