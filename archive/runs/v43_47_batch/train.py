"""Train distinct shallow descendants on fitting rows only."""
from common import *
import gc


def initialize():
    assert hashlib.sha256((ROOT / 'submission42.zip').read_bytes()).hexdigest() == PARENT_SHA
    plan = dict(parent='submission42.zip', parent_sha256=PARENT_SHA, confirmed_public_score=.65572,
        families=FAMILIES, fit_rows=734626, fitting='Original training samples and valid groups modulo4 equal0 only',
        selection='468 valid groups modulo4 equal2', audit='936 odd valid groups; historically reused',
        selection_rule='Best official metric in each family, within .0003 of42 and every20 within .001; freeze all five before audit',
        audit_rule='Report all five frozen models versus42, with paired95% intervals and unmasked diagnostics; no audit retuning',
        runtime_rule='Nine matched pairs against confirmed42, one CPU and BLAS thread. Conservative ratio=max(median ratio, paired75th percentile). Historical42 callback minutes times ratio plus measured startup must be below58.5minutes. No requirement of zero added work.',
        runtime_reference='runs/v38_42_batch/42_runtime.json; actual Linux runtime unmeasured',
        deployment='80k independent streaming rows per candidate; reset, skipped-output updates, causal prefixes; Python3.11; root solution.py;20MB; CRC;20k isolated ZIP bit equality',
        limitations='Historical validation reuse and inherited holdout label exposure; public gains unverified',
        external_data=False, inference_labels_or_scoring_mask=False)
    path = RUN / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        write(path, plan)
    path = ROOT / 'runs/public_results.json'
    ledger = json.loads(path.read_text())
    candidate = dict(ledger['unscored_candidates'].get('submission42', ledger['scored_candidates'].get('submission42', {})))
    candidate.update(version='submission42', archive='submission42.zip', sha256=PARENT_SHA,
        public_score=.65572, source='User explicitly reported submission42 as highest at0.65572', archive_identification='Explicit user identification', archive_retained=True)
    ledger['scored_candidates']['submission42'] = candidate
    ledger['unscored_candidates'].pop('submission42', None)
    ledger['submission42'] = .65572
    ledger['known_public_best'] = dict(version='submission42', archive='submission42.zip', sha256=PARENT_SHA, score=.65572)
    ledger['latest_candidate'] = candidate
    ledger['previous_batch_winner'] = dict(version='submission42', score=.65572, other_scores='Not supplied')
    ledger['archive_note'] = 'Best confirmed is submission42.zip at0.65572. Five shallow-tree descendants43-47 are being prepared. All scored archives remain unchanged.'
    write(path, ledger)
    (ROOT / 'runs/ACTIVE_EXPERIMENTS.md').write_text('# Active batch43-47\n\nBest confirmed: submission42.zip at0.65572, explicitly identified by the user. Training five shallow-tree descendants. See runs/v43_47_batch/plan.json and status.json. Preserve all completed fitting caches and scored archives.\n')


def prepare():
    if (RUN / 'fit_complete.json').exists():
        return
    h = np.load(OLD / 'fit_hidden.npy', mmap_mode='r')
    base = np.load(OLD / 'fit_reference.npy')
    n = len(h)
    hq = np.lib.format.open_memmap(RUN / 'fit_hidden_q.npy', mode='w+', dtype=np.int16, shape=(n, 128))
    pred = np.zeros((n, 2), np.float32)
    models = root_models()
    for a in range(0, n, 16384):
        b = min(a + 16384, n)
        hq[a:b] = hidden_quantize(np.array(h[a:b]))
        f = hq[a:b].astype(np.float32) / 1024
        delta = np.column_stack([m.predict(f, num_iteration=32, num_threads=1) for m in models]).astype(np.float32)
        pred[a:b] = base[a:b] + np.float32(.125) * delta
    hq.flush()
    np.save(RUN / 'fit_reference42.npy', pred)
    y = np.load(CACHE / 'y.npy')
    source = np.load(CACHE / 'source.npy')
    target, weight, obj = objective(y, pred, source)
    np.save(RUN / 'fit_target.npy', target)
    np.save(RUN / 'fit_weight.npy', weight)
    # Select original state inputs from fitting residual statistics only.
    q = np.load(CACHE / 'q.npy', mmap_mode='r')
    sq = np.zeros((2, 922)); sqq = np.zeros_like(sq); cross = np.zeros_like(sq)
    total = weight.sum(0, dtype=np.float64)
    for a in range(0, n, 8192):
        b = min(a + 8192, n)
        f = np.array(q[a:b], np.float64) / 128
        for k in (0, 1):
            w = weight[a:b, k].astype(np.float64)
            sq[k] += f.T @ w
            sqq[k] += (f * f).T @ w
            cross[k] += f.T @ (w * target[a:b, k])
    mt = (weight * target).sum(0, dtype=np.float64) / total
    var = sqq / total[:, None] - (sq / total[:, None]) ** 2
    covariance = cross / total[:, None] - sq / total[:, None] * mt[:, None]
    importance = np.max(abs(covariance) / np.sqrt(np.maximum(var, .01)), axis=0)
    selected = np.sort(np.argsort(importance)[-96:]).astype(np.int16)
    np.save(RUN / 'raw_indices.npy', selected)
    write(RUN / 'fit_complete.json', dict(rows=n, raw_inputs=selected.tolist(), objective=obj, selection_or_audit_labels=False))
    event('fit_reference42_ready', rows=n, original_features=96)


def train_forests(family):
    path = RUN / f'{family}_complete.json'
    if path.exists():
        return
    hq = np.load(RUN / 'fit_hidden_q.npy', mmap_mode='r')
    q = np.load(CACHE / 'q.npy', mmap_mode='r')
    ref = np.load(RUN / 'fit_reference42.npy')
    base = np.load(OLD / 'fit_reference.npy')
    indices = np.load(RUN / 'raw_indices.npy')
    mode = 'mixed' if family == '44' else 'forecast' if family == '46' else 'hidden'
    f = feature_matrix(mode, hq, q, ref, base, indices).astype(np.float32) / 1024
    source = np.load(CACHE / 'source.npy')
    if family == '45':
        source[:305472] *= 1.5
    target, weight, obj = objective(np.load(CACHE / 'y.npy'), ref, source)
    depth = 2 if family in ('44', '45') else 3
    params = dict(objective='regression', metric='None', learning_rate=.03, max_depth=depth,
        num_leaves=2**depth, min_data_in_leaf=3500 if family != '46' else 5000,
        lambda_l2=300., path_smooth=300., feature_fraction=.75, bagging_fraction=.8,
        bagging_freq=1, max_bin=31, bin_construct_sample_cnt=60000, num_threads=4,
        deterministic=True, force_col_wise=True, boost_from_average=False, verbosity=-1)
    seeds = (451025, 451029) if family == '45' else (int(family) * 10000 + 1025,)
    count = 24 if family == '45' else 48
    start = time.perf_counter()
    for si, seed in enumerate(seeds):
        params['seed'] = seed
        for k in (0, 1):
            model_path = RUN / f'{family}_seed{si}_target{k}.txt'
            if not model_path.exists():
                ds = lgb.Dataset(f, label=np.ascontiguousarray(target[:, k]), weight=np.ascontiguousarray(weight[:, k]), params=params)
                model = lgb.train(params, ds, num_boost_round=count)
                model.save_model(str(model_path))
                del ds, model
                gc.collect()
            event('shallow_training', candidate='submission' + family, seed=si, target=k,
                  trees=count, seconds=round(time.perf_counter() - start, 1))
    write(path, dict(mode=mode, seeds=list(seeds), params=params, rows=len(f), features=f.shape[1],
        trees_per_seed=count, source_original_multiplier=1.5 if family == '45' else 1., objective=obj, selection_or_audit_labels=False))


def train_leaf_refit():
    path = RUN / '47_complete.json'
    if path.exists():
        return
    f = np.load(RUN / 'fit_hidden_q.npy').astype(np.float32) / 1024
    target = np.load(RUN / 'fit_target.npy')
    weight = np.load(RUN / 'fit_weight.npy')
    models = root_models()
    coefs = {ridge: np.zeros((2, 256), np.float64) for ridge in (.3, 3., 30.)}
    start = time.perf_counter()
    for k, model in enumerate(models):
        ids = model.predict(f, pred_leaf=True, num_iteration=32, num_threads=1).astype(np.int16) + np.arange(32, dtype=np.int16) * 8
        gram = np.zeros((256, 256)); rhs = np.zeros(256)
        total = weight[:, k].sum(dtype=np.float64)
        for a in range(0, len(f), 8192):
            b = min(a + 8192, len(f))
            indicator = np.zeros((b - a, 256), np.float64)
            indicator[np.arange(b - a)[:, None], ids[a:b]] = 1.
            w = weight[a:b, k].astype(np.float64)
            weighted = indicator * np.sqrt(w[:, None])
            gram += weighted.T @ weighted
            rhs += indicator.T @ (w * target[a:b, k])
        std = np.sqrt(np.maximum(np.diag(gram) / total, .0001))
        normalized = gram / total / std[:, None] / std[None, :]
        for ridge in coefs:
            coefs[ridge][k] = np.linalg.solve(normalized + ridge * np.eye(256), rhs / total / std) / std
        np.savez(RUN / f'47_statistics_target{k}.npz', gram=gram, rhs=rhs, total=total, std=std)
        event('leaf_refit_statistics', target=k, seconds=round(time.perf_counter() - start, 1))
    for ridge, coef in coefs.items():
        np.savez(RUN / f'47_ridge{ridge:g}.npz', coef=coef)
    write(path, dict(rows=len(f), trees_unchanged=32, ridges=list(coefs), selection_or_audit_labels=False,
                     added_runtime_trees=0, source='Fitting residual at confirmed42'))


if __name__ == '__main__':
    setup(4)
    initialize()
    prepare()
    for family in ('43', '44', '45', '46'):
        train_forests(family)
    train_leaf_refit()
    event('all_shallow_descendants_trained')
