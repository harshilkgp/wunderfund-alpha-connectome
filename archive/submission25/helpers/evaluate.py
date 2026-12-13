"""Select on 468 sequences, then freeze and audit against the public model23."""
from core import *
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import psutil
import torch
from submission23.helpers.evaluate import Data
from submission21.helpers.fast_features import FastEncoder
from submission21.helpers.evaluate import paired, result
from submission25.helpers.numeric import heaps,predict_checkpoints,predict_selected


class Inputs:
    def __init__(self):
        self.data = Data()
        self.folder = RUN / 'features'
        self.folder.mkdir(exist_ok=True)
        self.mean, self.std, self.coef = fixed()

    def valid(self, g):
        path = self.folder / f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        f, base, y, masks, rows = self.data.valid(g, g % 4 == 2)
        z = np.clip((f - self.mean) / self.std, -8, 8)
        q = np.rint(z * np.float32(128)).astype(np.int16)
        linear = (z @ self.coef[:, :DIM].T + self.coef[:, DIM]).astype(np.float32)
        value = dict(q=q, linear=linear, base=base, y=y, scored=masks[0], alternate=masks[1])
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, **value)
        atomic_replace(tmp, path)
        return value

    def original(self, item):
        a = item['offset']
        b = a + item['count']
        ix = np.arange(a, b)
        f = packed_cache(ix)
        z = np.clip((f - self.mean) / self.std, -8, 8)
        yy = np.load(DATA / 'train_cache/y.npy', mmap_mode='r')
        y = np.array(yy[a:b], copy=True)
        yy._mmap.close()
        return dict(q=np.rint(z * 128).astype(np.int16),
                    linear=(z @ self.coef[:, :DIM].T + self.coef[:, DIM]).astype(np.float32),
                    base=f[:, -2:], y=y, scored=np.ones(b-a, bool), alternate=np.ones(b-a, bool))


def delta(d, models, trees, arrays=None):
    if arrays is not None:
        q=d['q']
        if any(m.num_feature()>DIM for m in models):
            from submission25.helpers.interactions import augment
            q=np.rint(augment(q.astype(np.float32)/128)*128).astype(np.int16)
        return predict_selected(q,d['linear'],*arrays,np.asarray(trees,np.int64))
    q = d['q'].astype(np.float32) * np.float32(1 / 128)
    if any(m.num_feature()>DIM for m in models):
        from submission25.helpers.interactions import augment
        q=augment(q)
    tree = np.column_stack([m.predict(q[:,:m.num_feature()], num_iteration=trees[k], num_threads=1)
                            for k, m in enumerate(models)])
    return (d['linear'] + tree).astype(np.float32)


def checkpoints(d,models):
    q=d['q'].astype(np.float32)*np.float32(1/128)
    if any(m.num_feature()>DIM for m in models):
        from submission25.helpers.interactions import augment
        q=augment(q)
    cumulative=np.zeros_like(d['linear'],dtype=np.float64)
    changes={}
    previous=0
    for trees in CHECKPOINTS:
        for k,m in enumerate(models):
            cumulative[:,k]+=m.predict(q[:,:m.num_feature()],start_iteration=previous,num_iteration=trees-previous,num_threads=1)
        changes[trees]=(d['linear']+cumulative).astype(np.float32)
        previous=trees
    return changes


def old_models():
    return [lgb.Booster(model_file=str(ROOT / f'runs/v23_shallow_residual/target{k}.txt')) for k in (0, 1)]


def baseline(d, models, arrays=None):
    return d['base'] + np.array([.25, .125], np.float32) * delta(d, models, [64, 64],arrays)


def stream(groups, inputs, workers=3):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {i: pool.submit(inputs.valid, g) for i, g in enumerate(groups[:workers*2])}
        for i, g in enumerate(groups):
            d = pending.pop(i).result()
            if i + workers*2 < len(groups):
                pending[i+workers*2] = pool.submit(inputs.valid, groups[i+workers*2])
            yield g, d


def select(inputs, families=FAMILIES, screen=False):
    models = {family: load_models(family) for family in families}
    arrays={family:heaps(models[family]) for family in families}
    for family in families:
        assert all((RUN/f'{family}_target{k}_complete.json').exists() for k in (0,1))
    total = np.zeros((len(families), len(CHECKPOINTS), len(BLENDS), 2, 2, 6))
    refs = np.zeros((2, 2, 6))
    old = old_models()
    old_arrays=heaps(old,64)
    groups = list(range(2, 1873, 4))
    start = time.perf_counter()
    for i, (g, d) in enumerate(stream(groups, inputs)):
        ref = baseline(d, old,old_arrays)
        with np.load(ROOT / f'runs/v23_shallow_residual/selection_cache/{g:05d}.npz') as z:
            expected = z['base'] + np.array([.25, .125], np.float32) * (z['tree_focused_64'] - z['base'])
        np.testing.assert_allclose(ref, expected, atol=3e-4, rtol=1e-5)
        masks = (d['scored'], d['alternate'])
        for di, keep in enumerate(masks):
            refs[di] += moments(d['y'][keep], ref[keep])
        for fi, family in enumerate(families):
            cache=RUN/'selection_predictions'/family
            cache.mkdir(parents=True,exist_ok=True)
            path=cache/f'{g:05d}.npz'
            if path.exists():
                with np.load(path) as z:changes={trees:z[str(trees)] for trees in CHECKPOINTS}
            else:
                q=d['q']
                if models[family][0].num_feature()>DIM:
                    from submission25.helpers.interactions import augment
                    q=np.rint(augment(q.astype(np.float32)/128)*128).astype(np.int16)
                numeric=predict_checkpoints(q,d['linear'],*arrays[family])
                changes={trees:numeric[ti] for ti,trees in enumerate(CHECKPOINTS)}
                if i==0 or not (RUN/f'numeric_verified_{family}.json').exists():
                    reference=checkpoints(d,models[family])
                    error=max(float(abs(changes[t]-reference[t]).max()) for t in CHECKPOINTS)
                    assert error<2e-6,error
                    (RUN/f'numeric_verified_{family}.json').write_text(json.dumps(dict(group=g,max_error=error,checkpoints=CHECKPOINTS)))
                np.savez(path,**{str(k):v for k,v in changes.items()})
            for ti, trees in enumerate(CHECKPOINTS):
                change = changes[trees]
                for ai, alpha in enumerate(BLENDS):
                    p = d['base'] + np.float32(alpha) * change
                    for di, keep in enumerate(masks):
                        total[fi, ti, ai, di] += moments(d['y'][keep], p[keep])
        if (i+1) % 32 == 0 or i+1 == len(groups):
            event('deep_forest_selection', groups=i+1, total=len(groups), seconds=round(time.perf_counter()-start, 1))
    ss = score(total)
    reference = score(refs)
    choices = []
    options=[(fi,ti,ai) for fi in range(len(families)) for ti in range(len(CHECKPOINTS)) for ai in range(len(BLENDS))]
    for f0,t0,a0 in options:
        for f1,t1,a1 in options:
            target_families=[families[f0],families[f1]]
            alternate=[ss[f0,t0,a0,1,0],ss[f1,t1,a1,1,1]]
            if 'scored' not in target_families and np.mean(alternate)<reference[1].mean()-1e-12:
                continue
            targets=[ss[f0,t0,a0,0,0],ss[f1,t1,a1,0,1]]
            choices.append(dict(family=target_families[0] if f0==f1 else 'mixed',target_families=target_families,
                                trees=[CHECKPOINTS[t0],CHECKPOINTS[t1]],blends=[BLENDS[a0],BLENDS[a1]],
                                target_scores=targets,alternate_target_scores=alternate,
                                selection_score=float(np.mean(targets))))
    best = max(choices, key=lambda v: v['selection_score'])
    best.update(selection_gain_vs_public23=best['selection_score'] - float(reference[0].mean()),
                public23_selection=result(reference[0]), public23_every20=result(reference[1]),
                selection_sequences=len(groups), minimum_selection_gain=.0003,
                audit_rule='Freeze before reading 936 odd validation audit scores; no audit refit',
                selection_rule='Independent target families/checkpoints64/128/256/512/blends0/.125/.25/.5/.75/1; any scored-family component targets official population, others retain every20 floor',
                public_score=None, known_public_best=.65534)
    prefix=('screen_'+families[0]) if screen else 'selection'
    np.savez(RUN / (prefix+'_moments.npz'), moments=total, reference=refs)
    (RUN / ((prefix+'.json') if screen else 'frozen_selection.json')).write_text(json.dumps(best, indent=2))
    event('deep_forest_family_screen' if screen else 'deep_forest_selection_frozen', **best)
    return best


def audit(inputs, config):
    if config['selection_gain_vs_public23'] < config['minimum_selection_gain']:
        event('deep_forest_rejected_on_selection', gain=config['selection_gain_vs_public23'])
        (RUN / 'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,
            reason='Gain over public23 below predeclared selection minimum', selection=config), indent=2))
        return
    models = models_for(config)
    old = old_models()
    selected_arrays=heaps(models)
    old_arrays=heaps(old,64)
    folder = RUN / 'audit_cache'
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256((RUN / 'frozen_selection.json').read_bytes()).hexdigest()
    manifest = folder / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())['fingerprint'] == digest
    manifest.write_text(json.dumps(dict(fingerprint=digest)))
    def collect(d):
        ref = baseline(d, old,old_arrays)
        pred = d['base'] + np.asarray(config['blends'], np.float32) * delta(d, models, config['trees'],selected_arrays)
        return np.asarray([[moments(d['y'][keep], p[keep]) for p in (pred, ref, d['base'])]
                           for keep in (d['scored'], d['alternate'])])
    groups = [g for g in range(1,1873,2) if not (folder/f'valid_{g:05d}.npz').exists()]
    start = time.perf_counter()
    for i, (g, d) in enumerate(stream(groups, inputs)):
        np.savez(folder/f'valid_{g:05d}.npz', moments=collect(d))
        if (i+1) % 48 == 0 or i+1 == len(groups):
            event('deep_forest_frozen_audit', groups=i+1, total=len(groups), seconds=round(time.perf_counter()-start,1))
    plan = json.loads((OLD/'cache_plan.json').read_text())
    holdout = [r for r in plan['records'] if r['role']=='holdout']
    for i, item in enumerate(holdout):
        path = folder/f"train_{item['group']:05d}.npz"
        if not path.exists():
            np.savez(path, moments=collect(inputs.original(item)))
        if (i+1) % 256 == 0 or i+1 == len(holdout):
            event('deep_forest_original_holdout', groups=i+1, total=len(holdout))
    values = []
    for source, ids in (('valid',range(1,1873,2)),('train',[r['group'] for r in holdout])):
        subset = []
        for g in ids:
            with np.load(folder/f'{source}_{g:05d}.npz') as z:
                subset.append(z['moments'])
        values.append(np.asarray(subset))
    valid, original = values
    s, ci = paired(valid[:,:,:2], 250270)
    h, hci = paired(original[:,:,:2], 250271)
    gain = s[:,0].mean(1) - s[:,1].mean(1)
    hg = h[:,0].mean(1) - h[:,1].mean(1)
    prev = json.loads((ROOT/'runs/v23_shallow_residual/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1], [prev['official'][k] for k in ('t0','t1')], atol=2e-7, rtol=0)
    passed = bool(gain[0]>.0003 and ci[0,0]>0 and
                  ('scored' in config.get('target_families',[config['family']]) or (gain[1]>=0 and hg[0]>=0 and hci[0,0]>0)))
    report = dict(official=result(s[0,0]), public23=result(s[0,1]), every20=result(s[1,0]),
                  public23_every20=result(s[1,1]), gain_vs_public23=gain.tolist(),
                  paired_bootstrap_interval95=ci.tolist(), original_holdout=result(h[0,0]),
                  original_holdout_public23=result(h[0,1]), original_holdout_gain=float(hg[0]),
                  original_holdout_interval95=hci[:,0].tolist(), quality_gate_passed=passed,
                  validation_audit_sequences=936, original_holdout_sequences=1061,
                  limitation='Supplied validation reused in prior experiments; inherited GRU/readouts used original-holdout labels. New residual training excludes selection and audit sequences.',
                  public_score=None, known_public_best=.65534)
    np.savez(RUN/'audit_moments.npz', validation=valid, original_holdout=original)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2))
    event('deep_forest_audit_complete', **report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--select-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--screen-family',choices=FAMILIES)
    args = parser.parse_args()
    threadpool_limits(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    p = psutil.Process()
    p.cpu_affinity([v for v in (0,10,12,14) if v in p.cpu_affinity()])
    FastEncoder().extract(np.zeros((1,112),np.float32), np.array([0],np.int64))
    inputs = Inputs()
    if args.screen_family:
        select(inputs,(args.screen_family,),True)
        return
    if args.prepare_only:
        groups = list(range(2,1873,4))
        start = time.perf_counter()
        for i, (g, d) in enumerate(stream(groups,inputs)):
            if (i+1)%48==0 or i+1==len(groups):
                event('deep_forest_selection_features', groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
        return
    path = RUN/'frozen_selection.json'
    config = json.loads(path.read_text()) if path.exists() else select(inputs)
    if not args.select_only:
        audit(inputs,config)


if __name__=='__main__':
    main()
