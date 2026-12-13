"""Causal, permutation-safe order-book summaries for the independent tree pilot."""
import numpy as np
from scipy.signal import lfilter

SPANS = (8, 32, 128, 512)
LAGS = (1, 32)
FEATURE_COUNT = 324


def extract(x, rows=None):
    """Compute from a complete sequence, retaining only requested output rows.

    All temporal calculations use current or preceding observations; no sequence
    identifiers, targets, masks or future normalization enter the feature vector.
    Index within a book side is not interpreted as a price/depth ordering.
    """
    x = np.clip(np.asarray(x, np.float32), -8, 8)
    if rows is None:
        rows = np.arange(len(x))
    out = np.empty((len(rows), FEATURE_COUNT), np.float32)
    out[:, :112] = x[rows]
    out[:, 112:164] = x[rows, :52] - x[rows, 52:104]
    aggregates = []
    drivers = []
    for offset in (0, 52):
        for first, last in ((0, 11), (11, 22), (22, 33), (33, 44)):
            values = x[:, offset + first:offset + last]
            mean = values.mean(axis=1)
            aggregates.extend((mean, values.std(axis=1), values.min(axis=1), values.max(axis=1)))
            drivers.append(mean)
        for first, last in ((44, 48), (48, 52)):
            values = x[:, offset + first:offset + last]
            mean = values.mean(axis=1)
            aggregates.extend((mean, values.std(axis=1)))
            drivers.append(mean)
    out[:, 164:204] = np.column_stack(aggregates)[rows]
    d = np.column_stack(drivers + [x[:, j] for j in range(104, 112)])
    pos = 204
    for span in SPANS:
        alpha = 2. / (span + 1.)
        smoothed, _ = lfilter([alpha], [1., -(1. - alpha)], d, axis=0,
                              zi=(1. - alpha) * d[:1].astype(np.float64))
        out[:, pos:pos+20] = d[rows] - smoothed[rows]
        pos += 20
    for lag in LAGS:
        out[:, pos:pos+20] = d[rows] - d[np.maximum(rows-lag, 0)]
        pos += 20
    assert pos == FEATURE_COUNT
    return out
