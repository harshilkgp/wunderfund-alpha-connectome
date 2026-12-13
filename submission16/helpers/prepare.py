"""Reuse fixed fit rows and spectral/CNN caches; roll out selected joint GRUs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submission16.helpers.core import *
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1); torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.set_flush_denormal(True)
    old = ROOT / 'runs/v12_latent'; parent = json.loads((old / 'cache_plan.json').read_text())
    records = parent['records']; n = parent['rows'] // 2
    fingerprint = hashlib.sha256((ROOT / 'runs/v15_combined/frozen_selection.json').read_bytes() + parent['fingerprint'].encode() + b'conditional456-six-experts-v1').hexdigest()
    folder = RUN / 'train_cache'; folder.mkdir(exist_ok=True)
    definitions = dict(x=(n, DIM), experts=(n, 6), base=(n, 2))
    for name, shape in definitions.items():
        p = folder / f'{name}.npy'
        if not p.exists():
            m = np.lib.format.open_memmap(p, mode='w+', dtype=np.float32, shape=shape); m.flush(); m._mmap.close()
    progress = folder / 'progress.npz'; done = 0; total = np.zeros(DIM); square = np.zeros(DIM); count = 0
    if progress.exists():
        with np.load(progress) as z:
            assert str(z['fingerprint'].item()) == fingerprint
            done = int(z['completed']); total = z['sum']; square = z['square']; count = int(z['count'])
    plan = dict(rows=n, features=DIM, experts=6, groups=len(records), original_groups=640, validfit_groups=469,
                parent='frozen model15', fingerprint=fingerprint, fit_rows='Identical half-sample used by14;640originalfit+469valid%4==0',
                feature_rule='Selected joint h0/h1, CNN48, spectral96, current32, mixed16, observed a8; full causal rollouts; no targets/mask/ids as inputs',
                source_weights='balanced: original1, valid .25+.75mask; unmasked: original1, valid .35; exact global-correlation affine target fitted on these rows only',
                selection='468valid%4==2;32states, shrinkage{.25,.5,1}; mean every20 floor at15; no new power/scale search',
                audit='Freeze state/coefs before936odd groups; never use audit to refit')
    (RUN / 'plan.json').write_text(json.dumps(plan, indent=2))
    if done < len(records):
        model = Frozen(); readers = {}; maps = {k: np.lib.format.open_memmap(folder/f'{k}.npy', mode='r+') for k in definitions}
        oldx = np.load(old/'train_cache/x.npy', mmap_mode='r'); oldy = np.load(old/'train_cache/y.npy', mmap_mode='r')
        spectral = np.load(ROOT/'runs/v14_fast_head/train_cache/x.npy', mmap_mode='r'); start = time.perf_counter()
        for i in range(done, len(records)):
            item = records[i]; source = item['source']; group = item['group']
            if source == 'valid': assert group % 4 == 0
            if source not in readers: readers[source] = Reader(source)
            x, y, mask = readers[source].read(group)
            seed = 120203+group+(1_000_000 if source == 'valid' else 0)
            rows = np.sort(np.random.default_rng(seed).choice(np.arange(99, 20000), item['count'], replace=False))[::2]
            a = item['offset']//2; b = a+len(rows); ix = slice(item['offset'], item['offset']+item['count'], 2)
            np.testing.assert_array_equal(y[rows], oldy[ix])
            xx, experts, base = model.extract(x, rows, spectral[a:b], oldx[ix, 256:304], oldx[ix, -2:])
            maps['x'][a:b] = xx; maps['experts'][a:b] = experts; maps['base'][a:b] = base
            if source == 'train':
                v = xx.astype(np.float64); total += v.sum(0); square += (v*v).sum(0); count += len(v)
            if i == done:
                with torch.no_grad():
                    zero = np.zeros((len(base), 2), np.float32)
                    raw = model.fast(torch.from_numpy(np.array(spectral[a:b])), torch.from_numpy(zero)).numpy()
                np.testing.assert_allclose(raw, experts[:, 4:], atol=1e-6, rtol=0)
            if (i+1) % 16 == 0 or i+1 == len(records):
                for v in maps.values(): v.flush(); v._mmap.close()
                tmp = progress.with_suffix('.tmp.npz')
                np.savez(tmp, fingerprint=np.asarray(fingerprint), completed=np.asarray(i+1), sum=total, square=square, count=np.asarray(count)); os.replace(tmp, progress)
                event('conditional_training_features', groups=i+1, total=len(records), seconds=round(time.perf_counter()-start,1))
                maps = {k: np.lib.format.open_memmap(folder/f'{k}.npy', mode='r+') for k in definitions}
        for v in maps.values(): v._mmap.close()
    mean = total/count; std = np.sqrt(np.maximum(square/count-mean*mean, .1**2))
    np.savez(RUN/'normalizer.npz', mean=mean.astype(np.float32), std=std.astype(np.float32), rows=np.asarray(count), source=np.asarray('Only original fit inputs'))
    (RUN/'cache_complete.json').write_text(json.dumps(dict(groups=len(records), rows=n, fingerprint=fingerprint), indent=2))
    event('conditional_cache_complete', rows=n)


if __name__ == '__main__': main()
