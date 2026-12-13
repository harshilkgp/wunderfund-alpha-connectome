"""Freeze five tree descendants on selection before their shared audit."""
from common import *
from submission30.helpers.evaluate import stream
import argparse


class Candidates:
    def __init__(self, frozen=None):
        self.root = RootForecast()
        self.raw_indices = np.load(RUN / 'raw_indices.npy')
        self.models = {}
        for family in ('43', '44', '45', '46'):
            for seed in ((0, 1) if family == '45' else (0,)):
                self.models[(family, seed)] = [lgb.Booster(model_file=str(RUN / f'{family}_seed{seed}_target{k}.txt')) for k in (0, 1)]
        self.leaves = {}
        for ridge in (.3, 3., 30.):
            with np.load(RUN / f'47_ridge{ridge:g}.npz') as z:
                self.leaves[f'ridge{ridge:g}'] = z['coef']
        if frozen is None:
            self.options = []
            for family in ('43', '44', '45', '46'):
                counts = (8, 16, 24) if family == '45' else (8, 16, 32) if family == '44' else (16, 32, 48)
                mode = 'mixed' if family == '44' else 'forecast' if family == '46' else 'hidden'
                for count in counts:
                    for blend in BLENDS:
                        self.options.append(dict(family=family, mode=mode, trees=count, blend=blend,
                            name=f'trees{count}_blend{blend:g}'))
            for name in self.leaves:
                for blend in BLENDS:
                    self.options.append(dict(family='47', mode='refit', name=name, blend=blend))
        else:
            self.options = [frozen[family]['option'] for family in FAMILIES]

    def predict(self, d):
        ref, base37, hq = self.root.predict(d)
        modes = {o['mode'] for o in self.options if o['family'] != '47'}
        features = {mode: feature_matrix(mode, hq, d['q'], ref, base37, self.raw_indices).astype(np.float32) / 1024 for mode in modes}
        deltas = {}
        for o in self.options:
            family = o['family']
            if family == '47':
                continue
            key = (family, o['trees'])
            if key in deltas:
                continue
            f = features[o['mode']]
            seeds = (0, 1) if family == '45' else (0,)
            values = [np.column_stack([m.predict(f, num_iteration=o['trees'], num_threads=1)
                for m in self.models[(family, seed)]]) for seed in seeds]
            deltas[key] = (sum(values) / len(values)).astype(np.float32)
        if any(o['family'] == '47' for o in self.options):
            f = hq.astype(np.float32) / 1024
            ids = [m.predict(f, num_iteration=32, pred_leaf=True, num_threads=1).astype(np.int16)
                   + np.arange(32, dtype=np.int16) * 8 for m in self.root.models]
            for name, coef in self.leaves.items():
                deltas[('47', name)] = np.column_stack([coef[k, ids[k]].sum(1) for k in (0, 1)]).astype(np.float32)
        out = []
        for o in self.options:
            key = (o['family'], o['name'] if o['family'] == '47' else o['trees'])
            out.append((ref + np.float32(o['blend']) * deltas[key]).astype(np.float32))
        return out + [ref, base37]

    def group_moments(self, d):
        p = np.array(self.predict(d))
        return np.array([all_moments(d['y'][d[key]], p[:, d[key]]) for key in ('scored', 'alternate')])


def fingerprint(options):
    h = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for pattern in ('*_target*.txt', '47_ridge*.npz', 'raw_indices.npy'):
        for p in sorted(RUN.glob(pattern)):
            h.update(p.name.encode()); h.update(p.read_bytes())
    h.update((RUN / 'common.py').read_bytes()); h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def collect(model, groups, population):
    folder = RUN / population
    folder.mkdir(exist_ok=True)
    path = folder / 'manifest.json'
    manifest = dict(fingerprint=fingerprint(model.options), options=model.options)
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        write(path, manifest)
    missing = [g for g in groups if not (folder / f'{g:05d}.npz').exists()]
    start = time.perf_counter()
    for i, (g, d) in enumerate(stream(missing)):
        np.savez(folder / f'{g:05d}.npz', moments=model.group_moments(d))
        if (i + 1) % 64 == 0 or i + 1 == len(missing):
            event('tree_evaluation', population=population, groups=i + 1, total=len(missing), seconds=round(time.perf_counter() - start, 1))
    values = []
    for g in groups:
        with np.load(folder / f'{g:05d}.npz') as z:
            values.append(z['moments'])
    return np.asarray(values)


def select():
    path = RUN / 'frozen_selection.json'
    if path.exists():
        return json.loads(path.read_text())
    model = Candidates()
    values = collect(model, list(range(2, 1873, 4)), 'selection_cache')
    s = score(values.sum(0))
    old = json.loads((OLD / 'frozen_selection.json').read_text())['42']['official']
    np.testing.assert_allclose(s[0, -2], [old[k] for k in ('t0', 't1')], atol=2e-7, rtol=0)
    table = []
    for i, o in enumerate(model.options):
        table.append(dict(option=o, official=result(s[0, i]), every20=result(s[1, i]), gain_vs42=float(s[0, i].mean() - s[0, -2].mean())))
    frozen = {}
    for family in FAMILIES:
        eligible = [i for i, o in enumerate(model.options) if o['family'] == family
                    and s[0, i].mean() >= s[0, -2].mean() - .0003 and s[1, i].mean() >= s[1, -2].mean() - .001]
        assert eligible, (family, 'No option clears prespecified viability floors')
        best = max(eligible, key=lambda i: s[0, i].mean())
        frozen[family] = dict(option=model.options[best], approach=FAMILIES[family],
            official=result(s[0, best]), every20=result(s[1, best]), reference42=result(s[0, -2]),
            reference42_every20=result(s[1, -2]), gain_vs42=float(s[0, best].mean() - s[0, -2].mean()),
            selection_sequences=468, public_score=None)
        event('tree_candidate_frozen', candidate='submission' + family, **frozen[family])
    write(RUN / 'selection_report.json', dict(candidates=table, frozen=frozen, audit_seen=False))
    write(path, frozen)
    return frozen


def audit(frozen):
    model = Candidates(frozen)
    values = collect(model, list(range(1, 1873, 2)), 'audit_cache')
    s = score(values.sum(0))
    old = json.loads((OLD / 'audit_report.json').read_text())['42']['official']
    np.testing.assert_allclose(s[0, -2], [old[k] for k in ('t0', 't1')], atol=2e-7, rtol=0)
    rng = np.random.default_rng(471075)
    draws = []
    for _ in range(2000):
        ss = score(values[rng.integers(0, len(values), len(values))].sum(0)).mean(-1)
        draws.append(ss[:, :5] - ss[:, -2, None])
    ci = np.quantile(draws, [.025, .975], axis=0)
    report = {}
    for i, family in enumerate(FAMILIES):
        gain = float(s[0, i].mean() - s[0, -2].mean())
        report[family] = dict(official=result(s[0, i]), every20=result(s[1, i]), reference42=result(s[0, -2]),
            reference42_every20=result(s[1, -2]), gain_vs42=gain, paired_interval95_vs42=ci[:, 0, i].tolist(),
            every20_gain_vs42=float(s[1, i].mean() - s[1, -2].mean()),
            statistically_positive_vs42=bool(gain > 0 and ci[0, 0, i] > 0), sequences=936,
            public_score=None, limitation='Historical validation reuse; intervals unadjusted for five comparisons; no audit retuning')
        event('tree_audit_result', candidate='submission' + family, **report[family])
    write(RUN / 'audit_report.json', report)
    np.savez(RUN / 'audit_moments.npz', moments=values)


def holdout(frozen):
    from submission25.helpers.core import packed_cache
    from submission23.helpers.core import fixed, DATA, OLD as ORIGINAL
    model = Candidates(frozen)
    mean, std, coef = fixed()
    records = [r for r in json.loads((ORIGINAL / 'cache_plan.json').read_text())['records'] if r['role'] == 'holdout']
    ydata = np.load(DATA / 'train_cache/y.npy', mmap_mode='r')
    folder = RUN / 'original_holdout_cache'; folder.mkdir(exist_ok=True)
    start = time.perf_counter()
    for i, r in enumerate(records):
        path = folder / f"{r['group']:05d}.npz"
        if not path.exists():
            ix = np.arange(r['offset'], r['offset'] + r['count'])
            f = packed_cache(ix); z = np.clip((f - mean) / std, -8, 8)
            d = dict(q=np.rint(z * 128).astype(np.int16), base=f[:, -2:],
                     linear=(z @ coef[:, :922].T + coef[:, 922]).astype(np.float32))
            np.savez(path, moments=all_moments(np.array(ydata[ix]), np.array(model.predict(d))))
        if (i + 1) % 256 == 0 or i + 1 == len(records):
            event('tree_original_holdout', groups=i + 1, total=len(records), seconds=round(time.perf_counter() - start, 1))
    values = []
    for r in records:
        with np.load(folder / f"{r['group']:05d}.npz") as z:
            values.append(z['moments'])
    s = score(np.asarray(values).sum(0))
    report = {family: dict(candidate=result(s[i]), reference42=result(s[-2]), gain_vs42=float(s[i].mean() - s[-2].mean()),
        sequences=len(records), rows=sum(r['count'] for r in records), inherited_label_exposure=True, used_to_refit=False)
        for i, family in enumerate(FAMILIES)}
    write(RUN / 'original_holdout_report.json', report)
    event('tree_original_holdout_complete', reports=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('select', 'audit', 'holdout', 'all'), default='all')
    args = parser.parse_args(); setup(2)
    for f in FAMILIES:
        assert (RUN / f'{f}_complete.json').exists()
    frozen = select()
    if args.stage in ('audit', 'all'):
        audit(frozen)
    if args.stage in ('holdout', 'all'):
        holdout(frozen)
