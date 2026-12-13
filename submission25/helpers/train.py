"""Reuse the completed binned cache; train two bounded forests reproducibly."""
from core import *
from threadpoolctl import threadpool_limits
import psutil
import gc


def main():
    threadpool_limits(1)
    proc = psutil.Process()
    cores = [v for v in (2, 4, 6, 8) if v in proc.cpu_affinity()]
    proc.cpu_affinity(cores)
    indices = np.load(ROOT / 'runs/v23_shallow_residual/fit_indices.npy')
    plan = json.loads((OLD / 'cache_plan.json').read_text())
    y = np.array(np.load(DATA / 'train_cache/y.npy', mmap_mode='r')[indices], np.float64)
    base = np.array(np.load(OLD / 'train_cache/base.npy', mmap_mode='r')[indices], np.float64)
    source = np.array(np.load(DATA / 'focused_weights.npy', mmap_mode='r')[indices], np.float64)
    mean, std, coef = fixed()
    linear = np.empty_like(base)
    for a in range(0, len(indices), 4096):
        b = min(a + 4096, len(indices))
        f = packed_cache(indices[a:b])
        z = np.clip((f - mean) / std, -8, 8)
        linear[a:b] = (z @ coef[:, :DIM].T + coef[:, DIM]).astype(np.float32)
    del f, z
    gc.collect()
    params = dict(objective='regression', metric='None', learning_rate=.04,
                  num_leaves=48, max_depth=6, min_data_in_leaf=600,
                  lambda_l2=100., path_smooth=100., feature_fraction=.75,
                  bagging_fraction=.85, bagging_freq=1, max_bin=31,
                  bin_construct_sample_cnt=40000, num_threads=len(cores),
                  deterministic=True, force_col_wise=True, feature_pre_filter=False,
                  boost_from_average=False, verbosity=-1, seed=250241)
    ds = lgb.Dataset(str(ROOT / 'runs/v23_shallow_residual/train.bin'),
                     params=params, free_raw_data=True)
    ds.construct()
    assert ds.num_data() == len(indices)
    for family in ('broad','domain'):
        weights = source.copy()
        if family == 'domain':
            weights[indices < plan['original_fit_rows']] *= .25
        # The affine target is the population Pearson gradient at the clipped
        # parent, estimated using fit rows only. Saturated parent rows anchor
        # the correction without spuriously differentiating through clipping.
        w = weights[:, None] * abs(y)
        clipped = np.clip(base, -2, 2)
        total = w.sum(0)
        my = (w * y).sum(0) / total
        mp = (w * clipped).sum(0) / total
        vy = (w * (y - my)**2).sum(0) / total
        vp = (w * (clipped - mp)**2).sum(0) / total
        cov = (w * (y - my) * (clipped - mp)).sum(0) / total
        beta = vp / cov
        bias = mp - beta * my
        active = (abs(base) < 2).astype(np.float64)
        target = active / (active + .02) * (y * beta + bias - base) - linear
        ww = w * (active + .02)
        (RUN / f'{family}_objective.json').write_text(json.dumps(
            dict(beta=beta.tolist(), bias=bias.tolist(), params=params,
                 fit_rows=len(indices), original_source_multiplier=.25 if family == 'domain' else 1.,
                 source='fit-only propensity, supplied fitting masks; no selection/audit labels'), indent=2))
        for k in (0, 1):
            done = RUN / f'{family}_target{k}_complete.json'
            if done.exists():
                continue
            ds.set_label(target[:, k])
            ds.set_weight(ww[:, k])
            ds.set_init_score(np.zeros(len(indices)))
            path = RUN / f'{family}_target{k}.txt'
            start = time.perf_counter()
            event('deep_forest_start', family=family, target=k, rows=len(indices))
            def callback(env):
                if (env.iteration + 1) % 64 == 0:
                    env.model.save_model(str(path))
                    event('deep_forest_training', family=family, target=k,
                          trees=env.iteration + 1, total=512,
                          seconds=round(time.perf_counter() - start, 1))
            callback.order = 20
            model = lgb.train(params, ds, num_boost_round=512, callbacks=[callback])
            model.save_model(str(path))
            done.write_text(json.dumps(dict(trees=model.num_trees(), rows=len(indices),
                                            seconds=time.perf_counter() - start), indent=2))
            del model
            gc.collect()
    event('deep_forest_training_complete')


if __name__ == '__main__':
    main()
