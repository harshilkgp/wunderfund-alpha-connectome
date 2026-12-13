"""Train all routes on the existing 734,626 fit-only rows; freeze before audit."""
from common import *
import argparse


def initialize():
    assert hashlib.sha256((ROOT / 'submission37.zip').read_bytes()).hexdigest() == PARENT_SHA
    plan = dict(parent='submission37.zip', parent_sha256=PARENT_SHA,
        reported_public_score=.65566, score_archive_identification='Latest archive inferred from user report on 2026-10-25',
        families=FAMILIES, fit_rows=734626, valid_fit_groups='group modulo 4 == 0',
        selection_groups='group modulo 4 == 2, 468 sequences', audit_groups='odd groups, 936 sequences',
        selection_rule='Freeze best official-mask option per family; require selection within .0005 of37 and every20 within .0015. Never retune using audit.',
        audit_rule='Report paired sequence-bootstrap intervals versus37 and26 for all five frozen candidates, without selecting among them.',
        runtime_rule='One CPU, one BLAS thread, matched public26 control; max(median ratio, paired75th percentile)<=1 and calibrated startup+callback<58.5min.',
        deployment_checks='Independent full-context streaming, finite outputs, reset, causal prefixes, isolated ZIP bit equality, size and Python3.11 syntax',
        limitations='Historical validation reuse and inherited original-holdout label exposure. Local metrics do not guarantee public gains. Actual Linux runtime unmeasured.',
        no_external_data=True, no_test_targets=True, no_inference_scoring_mask=True)
    path = RUN / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        write(path, plan)
    ledger_path = ROOT / 'runs/public_results.json'
    ledger = json.loads(ledger_path.read_text())
    candidate = dict(ledger['latest_candidate'])
    candidate.update(public_score=.65566, source='User-reported 2026-10-25 in resumed session',
        archive_identification='User said latest score; inferred submission37.zip from last completed candidate')
    ledger['scored_candidates']['submission37'] = candidate
    ledger.get('unscored_candidates', {}).pop('submission37', None)
    ledger['known_public_best'] = dict(version='submission37', score=.65566, archive='submission37.zip', sha256=PARENT_SHA)
    ledger['submission37'] = .65566
    ledger['latest_candidate'] = candidate
    ledger['archive_note'] = 'submission37.zip is the best user-reported archive at0.65566; identity inferred from latest completed candidate. Five new routes38-42 are in progress. All scored archives are preserved.'
    write(ledger_path, ledger)


def prepare():
    if (RUN / 'fit_complete.json').exists():
        return
    data = {k: np.load(CACHE / f'{k}.npy', mmap_mode='r') for k in ('q', 'base', 'linear')}
    n = len(data['q'])
    arrays = {k: np.lib.format.open_memmap(RUN / f'fit_{k}.npy', mode='w+', dtype=np.float32, shape=shape)
              for k, shape in dict(hidden=(n, 64), reference=(n, 2), raw=(n, 2), fixed=(n, 2)).items()}
    forecast = Forecast()
    start = time.perf_counter()
    for a in range(0, n, 8192):
        b = min(a + 8192, n)
        ref, h, raw, fixed = forecast.pieces({k: np.array(v[a:b]) for k, v in data.items()})
        for key, value in zip(('hidden', 'reference', 'raw', 'fixed'), (h, ref, raw, fixed)):
            arrays[key][a:b] = value
        if (a // 8192 + 1) % 16 == 0:
            event('fit_reference', rows=b, total=n, seconds=round(time.perf_counter() - start, 1))
    for v in arrays.values():
        v.flush()
        v._mmap.close()
    write(RUN / 'fit_complete.json', dict(rows=n, new_selection_or_audit_labels=False))
    event('fit_reference_complete', rows=n)


def train_neural(family):
    complete = RUN / f'{family}_complete.json'
    if complete.exists():
        return
    torch.manual_seed(391025 if family == '39' else 401025)
    data = {k: np.load(CACHE / f'{k}.npy', mmap_mode='r') for k in ('q', 'y', 'source')}
    n = len(data['q'])
    ref = np.array(np.load(RUN / 'fit_reference.npy'), np.float32)
    fixed = np.array(np.load(RUN / 'fit_fixed.npy'), np.float32)
    y = np.clip(np.array(data['y'], np.float32), -2, 2)
    source = np.array(data['source'], np.float32)
    if family == '40':
        source[:305472] *= 2.
    target, weights, obj = objective(y, ref, source)
    target = ref + target
    scale = np.maximum(np.mean(weights * (target - np.average(target, axis=0, weights=source)) ** 2, axis=0) / np.maximum(weights.mean(0), 1e-6), .05)
    net = parent()
    net.dropout.p = 0. if family == '39' else .2
    net.train()
    optimizer = torch.optim.AdamW([
        dict(params=net.project.parameters(), lr=2e-5, base_lr=2e-5),
        dict(params=net.out.parameters(), lr=8e-5, base_lr=8e-5),
        dict(params=net.skip.parameters(), lr=2e-5, base_lr=2e-5)], weight_decay=.001 if family == '39' else .02)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    checkpoint = RUN / f'{family}_checkpoint.pt'
    start_epoch = 0
    updates = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        net.load_state_dict(saved['model'])
        ema = saved['ema']
        optimizer.load_state_dict(saved['optimizer'])
        start_epoch, updates = saved['epoch'], saved['updates']
        torch.set_rng_state(saved['rng'])
    batch = 4096
    chunks = math.ceil(n / batch)
    start = time.perf_counter()
    for epoch in range(start_epoch, 6):
        permutation = np.random.default_rng(390100 + int(family) * 20 + epoch).permutation(n)
        total_loss = 0.
        for a in range(0, n, batch):
            ix = permutation[a:a + batch]
            q = torch.from_numpy(np.array(data['q'][ix], np.float32) / 128)
            yy = torch.from_numpy(y[ix])
            ww = torch.from_numpy(weights[ix])
            pp = torch.from_numpy(fixed[ix]) + torch.from_numpy(NEW) * net(q)
            teacher = torch.from_numpy(ref[ix])
            if family == '39':
                w = torch.from_numpy(source[ix, None]) * yy.abs()
                norm = w.sum(0).clamp_min(1e-6)
                my = (w * yy).sum(0) / norm
                clipped = pp.clamp(-2, 2)
                mp = (w * clipped).sum(0) / norm
                cov = (w * (yy - my) * (clipped - mp)).sum(0)
                vy = (w * (yy - my).square()).sum(0)
                vp = (w * (clipped - mp).square()).sum(0)
                corr = cov / (vy * vp).clamp_min(1e-10).sqrt()
                anchor = ((pp - teacher).square() * w / torch.from_numpy(scale)).sum(0) / norm
                loss = (-corr + .02 * anchor).mean()
            else:
                norm = ww.mean(0).clamp_min(1e-6)
                losses = ww * ((pp - torch.from_numpy(target[ix])).square() + .1 * (pp - teacher).square())
                loss = (losses.mean(0) / norm / torch.from_numpy(scale)).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            ratio = .15 + .85 * (1 + math.cos(math.pi * updates / (6 * chunks))) / 2
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * ratio
            optimizer.step()
            updates += 1
            total_loss += float(loss.detach()) * len(ix)
            with torch.no_grad():
                decay = min(.98, (1 + updates) / (10 + updates))
                for k, v in net.state_dict().items():
                    ema[k].mul_(decay).add_(v, alpha=1 - decay)
        saved = dict(model=net.state_dict(), ema=ema, optimizer=optimizer.state_dict(), epoch=epoch + 1,
                     updates=updates, rng=torch.get_rng_state())
        temp = checkpoint.with_suffix('.tmp.pt')
        torch.save(saved, temp)
        os.replace(temp, checkpoint)
        if epoch + 1 in (1, 3, 6):
            torch.save(dict(ema=ema), RUN / f'{family}_epoch_{epoch + 1}.pt')
        event('neural_training', family=family, epoch=epoch + 1, epochs=6, loss=total_loss / n,
              seconds=round(time.perf_counter() - start, 1))
    write(complete, dict(rows=n, epochs=6, objective=obj, selection_or_audit_labels=False,
        dropout=net.dropout.p, original_source_multiplier=2. if family == '40' else 1.))


def train_quadratic():
    if (RUN / '41_complete.json').exists():
        return
    hidden = np.load(RUN / 'fit_hidden.npy', mmap_mode='r')
    y = np.load(CACHE / 'y.npy')
    ref = np.load(RUN / 'fit_reference.npy')
    source = np.load(CACHE / 'source.npy')
    target, weight, obj = objective(y, ref, source)
    upper = np.triu_indices(64, 1)
    chosen = np.random.default_rng(411025).choice(len(upper[0]), 256, replace=False)
    pair = (upper[0][chosen], upper[1][chosen])
    dim = 384
    gram = np.zeros((2, dim, dim))
    rhs = np.zeros((2, dim))
    sumf = np.zeros((2, dim))
    sumt = np.zeros(2)
    total = weight.sum(0, dtype=np.float64)
    start = time.perf_counter()
    for a in range(0, len(hidden), 8192):
        b = min(a + 8192, len(hidden))
        h = np.array(hidden[a:b], np.float64)
        f = np.column_stack((h, h * h, h[:, pair[0]] * h[:, pair[1]]))
        for k in (0, 1):
            w = weight[a:b, k].astype(np.float64)
            wf = f * np.sqrt(w[:, None])
            gram[k] += wf.T @ wf
            rhs[k] += f.T @ (w * target[a:b, k])
            sumf[k] += f.T @ w
            sumt[k] += np.dot(w, target[a:b, k])
        if (a // 8192 + 1) % 24 == 0:
            event('quadratic_statistics', rows=b, total=len(hidden), seconds=round(time.perf_counter() - start, 1))
    stats = dict(gram=gram, rhs=rhs, sumf=sumf, sumt=sumt, total=total, pair=np.array(pair))
    np.savez(RUN / '41_fit_statistics.npz', **stats)
    for ridge in (.1, 1., 10.):
        matrix = np.zeros((2, 64, 64), np.float32)
        linear = np.zeros((2, 64), np.float32)
        bias = np.zeros(2, np.float32)
        for k in (0, 1):
            mean = sumf[k] / total[k]
            mt = sumt[k] / total[k]
            cov = gram[k] / total[k] - np.outer(mean, mean)
            cross = rhs[k] / total[k] - mean * mt
            std = np.sqrt(np.maximum(np.diag(cov), .0025))
            normalized = cov / std[:, None] / std[None, :]
            coef = np.linalg.solve(1.1 * normalized + ridge * np.eye(dim), cross / std) / std
            linear[k] = coef[:64]
            matrix[k, np.arange(64), np.arange(64)] = coef[64:128]
            matrix[k, pair[0], pair[1]] = coef[128:] * .5
            matrix[k, pair[1], pair[0]] = coef[128:] * .5
            bias[k] = mt / 1.1 - np.dot(mean, coef)
        np.savez(RUN / f'41_ridge{ridge:g}.npz', matrix=matrix, linear=linear, bias=bias)
    write(RUN / '41_complete.json', dict(rows=len(hidden), features=dim, objective=obj, ridges=[.1, 1., 10.], selection_or_audit_labels=False))
    event('quadratic_training_complete', seconds=round(time.perf_counter() - start, 1))


def train_forest():
    if (RUN / '42_complete.json').exists():
        return
    hidden = np.load(RUN / 'fit_hidden.npy')
    f = hidden_quantize(hidden).astype(np.float32) / 1024
    target, weight, obj = objective(np.load(CACHE / 'y.npy'), np.load(RUN / 'fit_reference.npy'), np.load(CACHE / 'source.npy'))
    params = dict(objective='regression', metric='None', learning_rate=.04, max_depth=3, num_leaves=8,
        min_data_in_leaf=2500, lambda_l2=200., path_smooth=200., feature_fraction=.8,
        bagging_fraction=.85, bagging_freq=1, max_bin=31, bin_construct_sample_cnt=60000,
        num_threads=4, deterministic=True, force_col_wise=True, boost_from_average=False,
        verbosity=-1, seed=421025)
    start = time.perf_counter()
    for k in (0, 1):
        path = RUN / f'42_target{k}.txt'
        if not path.exists():
            ds = lgb.Dataset(f, label=target[:, k], weight=weight[:, k], params=params)
            model = lgb.train(params, ds, num_boost_round=96)
            model.save_model(str(path))
        event('hidden_forest_trained', target=k, trees=96, seconds=round(time.perf_counter() - start, 1))
    write(RUN / '42_complete.json', dict(rows=len(f), features=f.shape[1], params=params, objective=obj, selection_or_audit_labels=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', '39', '40', '41', '42', 'all'), default='all')
    args = parser.parse_args()
    setup(4 if args.stage in ('41', '42') else 2)
    initialize()
    prepare()
    for family, function in (('39', lambda: train_neural('39')), ('40', lambda: train_neural('40')),
                             ('41', train_quadratic), ('42', train_forest)):
        if args.stage in (family, 'all'):
            function()
    event('requested_training_stages_complete', stage=args.stage)
