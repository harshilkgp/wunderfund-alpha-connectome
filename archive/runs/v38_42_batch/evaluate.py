"""Select five routes together, freeze them, then report all five on the audit."""
from common import *
from submission30.helpers.evaluate import stream
import argparse


class Candidates:
    def __init__(self, frozen=None):
        self.forecast = Forecast()
        all_nets = family_nets()
        self.options = []
        if frozen is None:
            self.nets = all_nets
            for family, name in self.nets:
                self.options.append(dict(family=family, name=name, kind='neural'))
            for name in quadratic_weights():
                for blend in (.125, .25, .5, 1.):
                    self.options.append(dict(family='41', name=name, blend=blend, kind='quadratic'))
            for trees in (32, 64, 96):
                for blend in (.125, .25, .5, 1.):
                    self.options.append(dict(family='42', name=f'trees{trees}', trees=trees, blend=blend, kind='forest'))
        else:
            self.options = [frozen[k]['option'] for k in FAMILIES]
            keys = {(o['family'], o['name']) for o in self.options if o['kind'] == 'neural'}
            self.nets = {k: v for k, v in all_nets.items() if k in keys}
        self.quadratics = quadratic_weights()
        self.forests = [lgb.Booster(model_file=str(RUN / f'42_target{k}.txt')) for k in (0, 1)]
        self.original26 = None
        from submission28.helpers.core import head26
        self.original26 = head26()

    def predict(self, d):
        ref, h, raw37, fixed = self.forecast.pieces(d)
        raw26, _ = evaluate_head(self.original26, d['q'])
        ref26 = d['base'].copy()
        # fixed[:,0] contains 75% of the original target0 tree correction.
        ref26[:, 0] += (fixed[:, 0] - d['base'][:, 0]) / np.float32(.75)
        ref26[:, 1] += np.float32(.25) * raw26[:, 1]
        predictions = {}
        for key, net in self.nets.items():
            raw, _ = evaluate_head(net, d['q'])
            predictions[key] = fixed + NEW * raw
        quadratic = {name: quadratic_delta(h, w) for name, w in self.quadratics.items()}
        qh = hidden_quantize(h).astype(np.float32) / 1024
        tree_counts = {o['trees'] for o in self.options if o['kind'] == 'forest'}
        forests = {n: np.column_stack([m.predict(qh, num_iteration=n, num_threads=1) for m in self.forests]).astype(np.float32)
                   for n in tree_counts}
        values = []
        for o in self.options:
            if o['kind'] == 'neural':
                p = predictions[(o['family'], o['name'])]
            elif o['kind'] == 'quadratic':
                p = ref + np.float32(o['blend']) * quadratic[o['name']]
            else:
                p = ref + np.float32(o['blend']) * forests[o['trees']]
            values.append(p.astype(np.float32))
        return values + [ref, ref26.astype(np.float32)]

    def group_moments(self, d):
        predictions = self.predict(d)
        return np.array([[moments(d['y'][d[key]], p[d[key]]) for p in predictions]
                         for key in ('scored', 'alternate')])


def fingerprint(options):
    digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for pattern in ('*_epoch_*.pt', '41_ridge*.npz', '42_target*.txt'):
        for p in sorted(RUN.glob(pattern)):
            digest.update(p.name.encode())
            digest.update(p.read_bytes())
    digest.update((RUN / 'common.py').read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def collect(model, groups, name):
    folder = RUN / name
    folder.mkdir(exist_ok=True)
    manifest = dict(fingerprint=fingerprint(model.options), options=model.options)
    path = folder / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest, 'Cache differs from frozen model or code'
    else:
        write(path, manifest)
    missing = [g for g in groups if not (folder / f'{g:05d}.npz').exists()]
    start = time.perf_counter()
    for i, (g, d) in enumerate(stream(missing)):
        np.savez(folder / f'{g:05d}.npz', moments=model.group_moments(d))
        if (i + 1) % 32 == 0 or i + 1 == len(missing):
            event('evaluation', population=name, groups=i + 1, total=len(missing),
                  seconds=round(time.perf_counter() - start, 1))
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
    old26 = json.loads((ROOT / 'runs/v26_dense_neural/frozen_selection.json').read_text())
    np.testing.assert_allclose(s[0, -1], old26['target_scores'], atol=2e-7, rtol=0)
    selected = {}
    table = []
    for i, option in enumerate(model.options):
        table.append(dict(option=option, official=result(s[0, i]), every20=result(s[1, i]),
                          gain_vs37=float(s[0, i].mean() - s[0, -2].mean())))
    for family in FAMILIES:
        indices = [i for i, o in enumerate(model.options) if o['family'] == family]
        eligible = [i for i in indices if s[0, i].mean() >= s[0, -2].mean() - .0005
                    and s[1, i].mean() >= s[1, -2].mean() - .0015]
        assert eligible, (family, 'No option meets the prespecified selection floors')
        best = max(eligible, key=lambda i: s[0, i].mean())
        selected[family] = dict(option=model.options[best], family=FAMILIES[family],
            official=result(s[0, best]), every20=result(s[1, best]),
            reference37=result(s[0, -2]), reference37_every20=result(s[1, -2]),
            reference26=result(s[0, -1]), gain_vs37=float(s[0, best].mean() - s[0, -2].mean()),
            every20_gain_vs37=float(s[1, best].mean() - s[1, -2].mean()),
            selection_sequences=468, public_score=None)
        event('candidate_frozen', candidate='submission' + family, **selected[family])
    write(RUN / 'selection_report.json', dict(candidates=table, frozen=selected, audit_seen=False))
    write(path, selected)
    return selected


def audit(frozen):
    model = Candidates(frozen)
    values = collect(model, list(range(1, 1873, 2)), 'audit_cache')
    s = score(values.sum(0))
    old = json.loads((ROOT / 'runs/v36_target0_reuse/audit_report.json').read_text())
    np.testing.assert_allclose(s[0, -2], [old['official'][k] for k in ('t0', 't1')], atol=2e-7, rtol=0)
    rng = np.random.default_rng(421075)
    draws = []
    for _ in range(2000):
        ss = score(values[rng.integers(0, len(values), len(values))].sum(0)).mean(-1)
        draws.append(np.stack((ss[:, :5] - ss[:, -2, None], ss[:, :5] - ss[:, -1, None]), axis=-1))
    ci = np.quantile(draws, [.025, .975], axis=0)
    report = {}
    for i, family in enumerate(FAMILIES):
        g37 = float(s[0, i].mean() - s[0, -2].mean())
        g26 = float(s[0, i].mean() - s[0, -1].mean())
        report[family] = dict(official=result(s[0, i]), reference37=result(s[0, -2]), reference26=result(s[0, -1]),
            every20=result(s[1, i]), reference37_every20=result(s[1, -2]),
            gain_vs37=g37, gain_vs26=g26,
            paired_interval95_vs37=ci[:, 0, i, 0].tolist(),
            paired_interval95_vs26=ci[:, 0, i, 1].tolist(),
            every20_gain_vs37=float(s[1, i].mean() - s[1, -2].mean()),
            statistically_positive_vs37=bool(g37 > 0 and ci[0, 0, i, 0] > 0),
            statistically_positive_vs26=bool(g26 > 0 and ci[0, 0, i, 1] > 0),
            audit_sequences=936, public_score=None,
            limitation='Historically reused validation split, not a new untouched holdout; no retuning after this audit')
        event('audit_result', candidate='submission' + family, **report[family])
    write(RUN / 'audit_report.json', report)
    np.savez(RUN / 'audit_moments.npz', moments=values)


def holdout(frozen):
    from submission25.helpers.core import packed_cache
    from submission23.helpers.core import fixed, DATA, OLD
    model = Candidates(frozen)
    mean, std, coef = fixed()
    records = [r for r in json.loads((OLD / 'cache_plan.json').read_text())['records'] if r['role'] == 'holdout']
    ydata = np.load(DATA / 'train_cache/y.npy', mmap_mode='r')
    folder = RUN / 'original_holdout_cache'
    folder.mkdir(exist_ok=True)
    manifest = dict(fingerprint=fingerprint(model.options))
    path = folder / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        write(path, manifest)
    start = time.perf_counter()
    for i, r in enumerate(records):
        path = folder / f"{r['group']:05d}.npz"
        if not path.exists():
            ix = np.arange(r['offset'], r['offset'] + r['count'])
            f = packed_cache(ix)
            z = np.clip((f - mean) / std, -8, 8)
            d = dict(q=np.rint(z * 128).astype(np.int16), base=f[:, -2:],
                     linear=(z @ coef[:, :922].T + coef[:, 922]).astype(np.float32))
            yy = np.array(ydata[ix])
            np.savez(path, moments=np.array([moments(yy, p) for p in model.predict(d)]))
        if (i + 1) % 128 == 0 or i + 1 == len(records):
            event('original_holdout', groups=i + 1, total=len(records), seconds=round(time.perf_counter() - start, 1))
    values = []
    for r in records:
        with np.load(folder / f"{r['group']:05d}.npz") as z:
            values.append(z['moments'])
    values = np.asarray(values)
    s = score(values.sum(0))
    report = {family: dict(candidate=result(s[i]), reference37=result(s[-2]), reference26=result(s[-1]),
        gain_vs37=float(s[i].mean() - s[-2].mean()), sequences=len(records),
        rows=sum(r['count'] for r in records), inherited_label_exposure=True, used_to_refit=False)
        for i, family in enumerate(FAMILIES)}
    write(RUN / 'original_holdout_report.json', report)
    event('original_holdout_complete', reports=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('select', 'audit', 'holdout', 'all'), default='all')
    args = parser.parse_args()
    setup(2)
    for family in ('39', '40', '41', '42'):
        assert (RUN / f'{family}_complete.json').exists()
    frozen = select()
    if args.stage in ('audit', 'all'):
        audit(frozen)
    if args.stage in ('holdout', 'all'):
        holdout(frozen)
