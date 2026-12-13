"""Synthetic illustration only: not the competition model or a score reproduction."""
import numpy as np


class CausalEMA:
    """Update on every row; reset before processing an independent sequence."""
    def __init__(self, alpha=0.2):
        if not 0 < alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.state = None

    def update(self, row):
        x = np.asarray(row, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('inputs must be finite')
        self.state = x.copy() if self.state is None else self.alpha*x + (1-self.alpha)*self.state
        return self.state.copy()


def global_weighted_pearson(targets, predictions, need_prediction, is_scored):
    """Two targets, global selected rows; float32 inputs and float64 arithmetic."""
    y = np.asarray(targets, dtype=np.float32).astype(np.float64)
    p = np.asarray(predictions, dtype=np.float32).astype(np.float64)
    need = np.asarray(need_prediction, dtype=bool)
    scored = np.asarray(is_scored, dtype=bool)
    if y.ndim != 2 or y.shape[1] != 2 or p.shape != y.shape:
        raise ValueError('targets and predictions must have shape (rows, 2)')
    if need.shape != (len(y),) or scored.shape != (len(y),):
        raise ValueError('masks must match the row count')
    if not np.isfinite(p[need]).all():
        raise ValueError('all required predictions must be finite, even on unscored rows')
    mask = need & scored
    if not mask.any():
        raise ValueError('no scored rows')
    if not np.isfinite(y[mask]).all():
        raise ValueError('scored targets must be finite')
    y, p = np.clip(y[mask], -2, 2), np.clip(p[mask], -2, 2)
    result = []
    for k in range(2):
        w = np.abs(y[:, k]); total = w.sum()
        if total < 1e-8:
            result.append(0.0); continue
        a = y[:, k] - np.dot(w, y[:, k])/total
        b = p[:, k] - np.dot(w, p[:, k])/total
        va, vb = np.dot(w, a*a)/total, np.dot(w, b*b)/total
        if np.sqrt(va) <= 1e-8 or np.sqrt(vb) <= 1e-8:
            result.append(0.0)
        else:
            result.append(float(np.clip(np.dot(w, a*b)/total/np.sqrt(va*vb), -1, 1)))
    return float(np.mean(result))


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1000, 2)).astype(np.float32)
    ema = CausalEMA()
    p = np.array([ema.update(row) for row in x])
    y = (0.5*x + rng.normal(scale=0.2, size=x.shape)).astype(np.float32)
    need = np.arange(len(x)) >= 99
    scored = np.ones(len(x), dtype=bool)
    print('Synthetic demonstration only; not a competition result.')
    print(f'Weighted Pearson: {global_weighted_pearson(y, p, need, scored):.6f}')
