"""Streaming, full-data GRU training template for the Connectome task.

This deliberately reads one Parquet row group (one 20,000-row sequence) at a
time and trains on ordered chunks, so it never loads the 29 GB training file
into RAM.  It is a starting point for experiments; the supplied baseline is
the currently validated submission model.
"""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pathlib import Path
import argparse
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from utils import FEATURE_COLUMNS, TARGET_COLUMNS, WARMUP


class GRUPredictor(nn.Module):
    def __init__(self, hidden=128, layers=2):
        super().__init__()
        self.gru = nn.GRU(112, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, h=None):
        z, h = self.gru(x, h)
        return self.head(z), h


def train(args):
    torch.set_num_threads(args.threads)
    model = GRUPredictor(args.hidden, args.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.SmoothL1Loss()
    pf = pq.ParquetFile(args.train)

    for epoch in range(args.epochs):
        total, count = 0.0, 0
        for gi in range(pf.num_row_groups):
            tab = pf.read_row_group(gi, use_threads=False)
            x = np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype("float32")
            y = np.column_stack([tab[c].to_numpy() for c in TARGET_COLUMNS]).astype("float32")
            h = None
            for start in range(0, len(x), args.chunk):
                stop = min(start + args.chunk, len(x))
                xb = torch.from_numpy(x[start:stop]).unsqueeze(0)
                yb = torch.from_numpy(y[start:stop]).unsqueeze(0)
                pred, h = model(xb, h)
                h = h.detach()
                # Warm-up supplies context but is not a training target.
                local_start = WARMUP - start
                if local_start < 0:
                    local_start = 0
                if local_start < pred.shape[1]:
                    loss = loss_fn(pred[:, local_start:], yb[:, local_start:])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    total += float(loss) * (pred.shape[1] - local_start)
                    count += pred.shape[1] - local_start
        print(f"epoch={epoch + 1} loss={total / max(count, 1):.6f}", flush=True)
        torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="datasets/train.parquet")
    p.add_argument("--output", default="gru_full.pt")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--threads", type=int, default=2)
    train(p.parse_args())
