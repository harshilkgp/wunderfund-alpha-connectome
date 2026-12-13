"""Conditional expert mixing over frozen, causal GRU/CNN/spectral states."""
from pathlib import Path
import os, sys, json, time, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
from torch import nn
from submission14.helpers.core import Encoder, Head as FastHead, Reader
from submission11.helpers.core import JointNet
from submission11.helpers.evaluate import recurrent_session, numpy_head, readout, gru_readout
from submission12.helpers.core import Extractor as PublicExtractor
from submission12.helpers.fast_features import fixed_features_at, cnn_features
from submission8.helpers.model import TemporalNet
from submission8.helpers.data import normalizer as cnn_normalizer
from concurrent.futures import ThreadPoolExecutor
from submission8.helpers.evaluate import moments, score, calibrate

RUN = ROOT / 'runs/v16_conditional'
RUN.mkdir(parents=True, exist_ok=True)
DIM = 456
PARENT = json.loads((ROOT / 'runs/v15_combined/frozen_selection.json').read_text())


def event(phase, **extra):
    d = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), **extra)
    p = RUN / 'status.json'; tmp = p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(d, indent=2)); os.replace(tmp, p)
    print(json.dumps(d), flush=True)


def save(path, data):
    tmp = path.with_suffix('.tmp.pt'); torch.save(data, tmp); os.replace(tmp, path)


def parent_head():
    assert PARENT['head_state'] == 'orthogonal_pass5_ema'
    m = FastHead()
    m.load_state_dict(torch.load(ROOT / 'runs/v14_fast_head/orthogonal_epoch_5.pt', map_location='cpu', weights_only=False)['ema'])
    m.eval()
    return m


def fast_features(head, f):
    with torch.no_grad():
        z = (torch.from_numpy(np.array(f, dtype=np.float32, copy=True, order='C')) - head.mean) / head.std
        current = torch.relu(head.current(z[:, 96:]))
        memory = torch.tanh(head.memory(z[:, :96]))
        product = head.product(current) * memory
        mixed = torch.relu(head.mix(torch.cat((current, memory, product), dim=-1)))
        delta = head.out(mixed) + head.skip(z)
    return current.numpy(), mixed.numpy(), delta.numpy()


def pack(h0, h1, cnn, f, current, mixed, a):
    result = np.column_stack((h0, h1, cnn, f[:, :96], current, mixed, np.clip(a, -6, 6))).astype(np.float32)
    assert result.shape == (len(h0), DIM) and np.isfinite(result).all()
    return result


class Frozen:
    def __init__(self):
        assert PARENT['joint_state'] == 'pass4_half'
        state = torch.load(ROOT / 'runs/v11_joint/epoch_4.pt', map_location='cpu', weights_only=False)
        selected = {k: .5 * state['initial'][k] + .5 * state['model'][k] for k in state['model']}
        self.joint = JointNet(); self.joint.load_state_dict(selected); self.joint.eval()
        exported = self.joint.export_grus()
        self.session = recurrent_session(exported); self.head = numpy_head(self.joint)
        self.fast = parent_head(); self.encoder = None; self.cnn = None; self.cnn_norm = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        with np.load(ROOT / 'submission9/legacy_weights.npz') as z:
            self.legacy = {k: z[k] for k in z.files}

    def extract(self, x, rows, f=None, cnn=None, tcn=None):
        zeros = np.zeros((1, 1, 128), np.float32)
        def recurrent():
            torch.set_flush_denormal(True)
            return self.session.run(['h0', 'h1'], dict(x=x[:, None], s0=zeros, s1=zeros))
        future = self.pool.submit(recurrent)
        if f is None:
            if self.encoder is None: self.encoder = Encoder()
            f = self.encoder.extract(x, rows)
        if cnn is None:
            if self.cnn is None:
                self.cnn = TemporalNet()
                self.cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)['model'])
                self.cnn.eval();self.cnn_norm=cnn_normalizer()
            cf=cnn_features(x,self.cnn_norm['mean'],self.cnn_norm['std'])
            with torch.no_grad():
                xx=torch.from_numpy(cf[None]);hidden=torch.relu(self.cnn.embed(xx))
                for block,state in zip(self.cnn.blocks,self.cnn.initial(1)):hidden,_=block(hidden,state)
                latent=self.cnn.final_norm(hidden)
                cnn=latent.numpy()[0,rows].copy();tcn=(self.cnn.head(latent)+self.cnn.skip(xx)).numpy()[0,rows].copy()
        fixed = fixed_features_at(x, rows, self.legacy)
        hh=future.result();h0,h1=(h[rows,0,0] for h in hh)
        gru = gru_readout(h1, fixed, self.head)
        prior = calibrate(readout(h0, h1, fixed, tcn, self.head), PARENT['joint_calibration'])
        self.last_prior = prior
        current, mixed, delta = fast_features(self.fast, f)
        alpha = np.asarray([t['blend'] for t in PARENT['targets']], np.float32)
        base = calibrate((prior + alpha * delta).astype(np.float32),
                         dict(scales=[t['scale'] for t in PARENT['targets']], powers=[t['power'] for t in PARENT['targets']]))
        features = pack(h0, h1, cnn, f, current, mixed, x[rows, 104:112])
        # Two forecasts from each specialist plus the spectral/current correction.
        experts = np.column_stack((gru, tcn, delta)).astype(np.float32)
        return features, experts, base


class ConditionalHead(nn.Module):
    def __init__(self):
        super().__init__()
        with np.load(RUN / 'normalizer.npz') as z:
            self.register_buffer('mean', torch.from_numpy(z['mean'].copy()))
            self.register_buffer('std', torch.from_numpy(z['std'].copy()))
        self.l0 = nn.Linear(DIM, 32); self.l1 = nn.Linear(32, 16)
        self.out = nn.Linear(16, 8); self.skip = nn.Linear(DIM, 2, bias=False)
        self.dropout = nn.Dropout(.15)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias); nn.init.zeros_(self.skip.weight)

    def forward(self, x, experts, base):
        z = ((x - self.mean) / self.std).clamp(-8, 8)
        h = self.dropout(torch.relu(self.l0(z)))
        h = self.dropout(torch.relu(self.l1(h)))
        out = self.out(h)
        gates = .25 * torch.tanh(out[:, 2:].reshape(-1, 3, 2))
        differences = torch.cat((experts[:, :4].reshape(-1, 2, 2).clamp(-2, 2) - base[:, None].clamp(-2, 2),
                                 experts[:, 4:6, None].transpose(1, 2).clamp(-2, 2)), dim=1)
        delta = out[:, :2] + self.skip(z) + (gates * differences).sum(1)
        return base + delta


def candidates():
    result = {}
    for objective in ('balanced', 'unmasked'):
        for epoch in range(1, 9):
            state = torch.load(RUN / f'{objective}_epoch_{epoch}.pt', map_location='cpu', weights_only=False)
            for key in ('model', 'ema'):
                result[f'{objective}_pass{epoch}_{key}'] = state[key]
    return result
