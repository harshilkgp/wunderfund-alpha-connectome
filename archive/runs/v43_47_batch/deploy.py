"""Standalone native payloads for five shallow-tree descendants of42."""
from common import *
import ast, zipfile, importlib.util, subprocess, argparse
from types import SimpleNamespace


def export():
    from evaluate import Candidates
    frozen = json.loads((RUN / 'frozen_selection.json').read_text())
    audit = json.loads((RUN / 'audit_report.json').read_text())
    model = Candidates(frozen)
    rf, rt, rl, ri = heaps(model.root.models, 32, .125)
    with np.load(ROOT / 'submission42/neural_weights.npz') as z:
        np.testing.assert_array_equal(rf, z['forest_features'])
        np.testing.assert_array_equal(rt, z['forest_thresholds'])
        np.testing.assert_allclose(rl, z['forest_leaves'] * .125, atol=0, rtol=0)
    archive = ROOT / 'submission42.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == PARENT_SHA
    for family, selected in frozen.items():
        stage = ROOT / ('submission' + family); stage.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            files = [n for n in z.namelist() if n.endswith(('.py', '.npz'))]
            for name in files:
                (stage / name).write_bytes(z.read(name))
        option = selected['option']
        features, thresholds, leaves = rf.copy(), rt.copy(), rl.copy()
        if family == '47':
            coef = model.leaves[option['name']].reshape(2, 32, 8)
            for k in (0, 1):
                for t in range(32):
                    leaves[k, t] += option['blend'] * coef[k, t, ri[k, t]]
        else:
            seeds = (0, 1) if family == '45' else (0,)
            for seed in seeds:
                ef, et, el, _ = heaps(model.models[(family, seed)], option['trees'], option['blend'] / len(seeds))
                features = np.concatenate((features, ef), axis=1)
                thresholds = np.concatenate((thresholds, et), axis=1)
                leaves = np.concatenate((leaves, el), axis=1)
        raw_indices = model.raw_indices if option['mode'] == 'mixed' else np.empty(0, np.int16)
        pred_mode = 1 if option['mode'] == 'forecast' else 0
        feature_count = 128 + len(raw_indices) + (6 if pred_mode else 0)
        with np.load(stage / 'neural_weights.npz') as z:
            w = {k: z[k] for k in z.files}
        w.update(forest_features=features, forest_thresholds=thresholds, forest_leaves=leaves,
            forest_blend=np.ones(2, np.float32), root_trees=np.full(2, 32, np.float32),
            raw_indices=raw_indices.astype(np.float32), pred_mode=np.array([pred_mode], np.float32))
        np.savez_compressed(stage / 'neural_weights.npz', **w)
        source = (stage / 'solution.py').read_text()
        assert source.count("'forest_leaves','forest_blend')") == 1
        source = source.replace("'forest_leaves','forest_blend')", "'forest_leaves','forest_blend','root_trees','raw_indices','pred_mode')")
        source = source.replace('forest_leaves,forest_blend=weights', 'forest_leaves,forest_blend,root_trees,raw_indices,pred_mode=weights')
        source = source.replace('z,h,joint,delta,skip,hquant=state', 'z,h,joint,delta,skip,hquant,rootout=state')
        source = source.replace('(928,64,128,2,2,128)', f'(928,64,128,2,2,{feature_count},2)')
        source = source.replace('for i in (4,6):weights[i]=np.asfortranarray(weights[i])', 'for i in (4,6):weights[i]=np.ascontiguousarray(weights[i])')
        begin = source.index('    for j in range(128):\n        hquant[j]=np.rint(joint[j]*np.float32(1024))')
        end = source.index('\n\n_CLASSES={}', begin)
        source = source[:begin] + '''    for j in range(128):
        hquant[j]=np.rint(joint[j]*np.float32(1024))
    for j in range(len(raw_indices)):
        hquant[128+j]=z[np.int32(raw_indices[j])]*np.float32(1024)
    for k in range(2):
        correction=np.float64(0)
        for t in range(np.int32(root_trees[k])):
            node=0
            for depth in range(3):
                feature=np.int32(forest_features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>forest_thresholds[k,t,node])
            correction+=forest_leaves[k,t,node-7]
        rootout[k]=result[k]+np.float32(correction)
    if pred_mode[0]!=0:
        for k in range(2):
            hquant[128+k]=np.rint(min(max(rootout[k],np.float32(-8)),np.float32(8))*np.float32(1024))
            hquant[130+k]=np.rint(min(abs(rootout[k]),np.float32(8))*np.float32(1024))
            difference=rootout[k]-result[k]
            hquant[132+k]=np.rint(min(max(difference,np.float32(-8)),np.float32(8))*np.float32(1024))
    for k in range(2):
        correction=np.float64(0)
        for t in range(np.int32(root_trees[k]),forest_features.shape[1]):
            node=0
            for depth in range(3):
                feature=np.int32(forest_features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>forest_thresholds[k,t,node])
            correction+=forest_leaves[k,t,node-7]
        result[k]=rootout[k]+np.float32(correction)

''' + source[end:]
        source = "import os\nfor key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'\n" + source
        (stage / 'solution.py').write_text(source, encoding='utf-8')
        p = stage / 'parent23.py'
        p.write_text(p.read_text().replace('weights[2]=np.asfortranarray(weights[2])', 'weights[2]=np.ascontiguousarray(weights[2])'))
        p = stage / 'parent14.py'
        p.write_text(p.read_text().replace('for i in (0,2,4,5,7,9):', 'for i in (0,4,5,7):'))
        for name in files:
            if name.endswith('.py'):
                ast.parse((stage / name).read_text(), feature_version=(3, 11))
        with zipfile.ZipFile(archive) as z:
            for name in files:
                if name not in ('solution.py', 'parent23.py', 'parent14.py', 'neural_weights.npz'):
                    assert (stage / name).read_bytes() == z.read(name)
            with np.load(stage / 'neural_weights.npz') as new, np.load(__import__('io').BytesIO(z.read('neural_weights.npz'))) as original:
                for name in ('mean', 'std', 'project', 'bproject', 'out', 'bout', 'skip', 'bskip', 'old_weight', 'new_weight'):
                    np.testing.assert_array_equal(new[name], original[name])
        write(stage / 'MODEL.json', dict(candidate='submission' + family, approach=FAMILIES[family],
            parent_archive='submission42.zip', parent_sha256=PARENT_SHA, parent_confirmed_public_score=.65572,
            frozen_selection=selected, audit=audit[family], training=json.loads((RUN / f'{family}_complete.json').read_text()),
            additional_feature_split_nodes=int(np.count_nonzero(features[:, 32:] >= 128)),
            public_score=None, backbone_and_neural_coefficients_frozen=True, inference_labels_or_mask=False,
            external_data=False, runtime_layout='Measured faster C storage for small matrices; same learned coefficients',
            limitation='Historical validation reuse and inherited original holdout exposure; actual Linux runtime and public gain unmeasured'))
        (stage / 'ATTRIBUTION.md').write_text('Only supplied competition data used. Frozen backbone/neural head and root correction from submission42. The inherited state-space model follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Mathematical activation lookup tables contain no external data.\n')
        write(RUN / f'{family}_runtime_manifest.json', dict(files=files,
            hashes={n: hashlib.sha256((stage / n).read_bytes()).hexdigest() for n in files}))
        event('tree_payload_exported', candidate='submission' + family, option=option,
              total_trees_per_target=features.shape[1], feature_count=feature_count)


def references():
    from evaluate import Candidates
    from submission28.helpers.prepare import Frozen
    from submission22.helpers.core import pack
    from submission28.helpers.core import Reader
    model = Candidates(json.loads((RUN / 'frozen_selection.json').read_text()))
    frozen = Frozen(); reader = Reader('valid')
    for g in (1, 2, 101, 1001):
        path = RUN / f'independent_{g}.npz'
        if path.exists():
            continue
        x, y, mask = reader.read(g)
        d = frozen.extract(x, y, mask, np.arange(len(x), dtype=np.int64), 'valid')
        f = np.column_stack((d['n'], d['current'])).astype(np.float32)
        with torch.no_grad():
            raw = frozen.head(torch.from_numpy(f), torch.from_numpy(d['base9'])).numpy()
        base = d['base9']
        p14 = (base + np.array([.25, .125], np.float32) * (raw - base)) * np.array([1.5, 1.25], np.float32)
        packed = pack(f, d['hidden'], p14)
        z = np.clip((packed - frozen.mean) / frozen.std, -8, 8)
        data = dict(q=np.rint(z * 128).astype(np.int16), base=p14,
                    linear=(z @ frozen.coef[:, :922].T + frozen.coef[:, 922]).astype(np.float32))
        predictions = model.predict(data)
        with np.load(OLD / f'independent_{g}.npz') as previous:
            np.testing.assert_array_equal(x, previous['x'])
            np.testing.assert_allclose(predictions[-2], previous['expected'][4], atol=2e-7, rtol=0)
        np.savez(path, x=x, y=y, mask=mask, expected=np.array(predictions[:5]), reference42=predictions[-2])
        event('tree_independent_reference_ready', group=g, rows=len(x))


def load_native(stage, alias):
    for name in ('solution', 'parent23', 'parent14', 'backbone', 'legacy_gru', 'temporal_net', 'spectral_net', 'fast_activations'):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(stage))
    try:
        spec = importlib.util.spec_from_file_location(alias, stage / 'solution.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:
        sys.path.pop(0)


def verify_one(family):
    index = list(FAMILIES).index(family)
    stage = ROOT / ('submission' + family)
    manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
    for name, digest in manifest['hashes'].items():
        assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest
    start = time.perf_counter(); net = load_native(stage, 'tree_verify_' + family)
    reports = []; repeated = None; isolated = None; cold = None
    for g in (1, 2, 101, 1001):
        with np.load(RUN / f'independent_{g}.npz') as z:
            x, y, mask, expected, parent = z['x'], z['y'], z['mask'], z['expected'][index], z['reference42']
        actual = np.zeros_like(expected)
        for j, row in enumerate(x):
            p = net.predict(SimpleNamespace(seq_ix=g, step_in_seq=j, need_prediction=j >= 99, state=row))
            if g == 1 and j == 99:
                cold = time.perf_counter() - start
                event('tree_native_cold_ready', candidate='submission' + family, seconds=round(cold, 1))
            if j < 99:
                assert p is None
            else:
                assert p.shape == (2,) and p.dtype == np.float32 and np.isfinite(p).all()
                actual[j] = p
        error = abs(actual[99:] - expected[99:]); large = float(np.any(error > 3e-4, axis=1).mean())
        assert large < .005, (family, g, large)
        keep = mask & (np.arange(len(x)) >= 99)
        impact = score(moments(y[keep], actual[keep])) - score(moments(y[keep], expected[keep]))
        assert abs(impact).max() < 2e-5, (family, g, impact)
        change = abs(actual[99:] - parent[99:])
        assert change.max() > 1e-6
        report = dict(group=g, rows=len(x), max_error=float(error.max()), error_over_3e_4_fraction=large,
            target_metric_delta=impact.tolist(), changed_fraction_vs42=float(np.any(change > 1e-6, axis=1).mean()))
        reports.append(report); event('tree_stream_verified', candidate='submission' + family, **report)
        if repeated is None:
            repeated = (x[:1500].copy(), actual[:1500].copy())
        if g == 101:
            isolated = (x.copy(), actual.copy())
    for j, row in enumerate(repeated[0]):
        need = j >= 99 and j % 3 != 0
        p = net.predict(SimpleNamespace(seq_ix=887771, step_in_seq=j, need_prediction=need, state=row))
        if need:
            np.testing.assert_array_equal(p, repeated[1][j])
        else:
            assert p is None
    x, expected = isolated; changed = x.copy()
    changed[768:] = np.random.default_rng(471080).normal(size=changed[768:].shape)
    for j, row in enumerate(changed[:1500]):
        p = net.predict(SimpleNamespace(seq_ix=887772, step_in_seq=j, need_prediction=j >= 99, state=row))
        if 99 <= j < 768:
            np.testing.assert_array_equal(p, expected[j])
    np.savez(RUN / f'{family}_isolation_inputs.npz', x=x, expected=expected)
    write(RUN / f'{family}_stream_verification.json', dict(independent_streaming_rows=80000, sequences=reports,
        resets='bitexact', skipped_output_state_updates='bitexact', causal_prefix='bitexact',
        python311_syntax='passed', no_inference_labels_or_mask=True, cold_seconds=cold))
    return net, cold, x


def verify_batch(families=None):
    import psutil
    process = psutil.Process(); allowed = process.cpu_affinity()
    chosen = 0 if 0 in allowed else allowed[0]; process.cpu_affinity([chosen]); threadpool_limits(1)
    torch.set_flush_denormal(False)
    with np.load(RUN / 'independent_101.npz') as z:
        x = z['x']
    start = time.perf_counter(); control = load_native(ROOT / 'submission42', 'confirmed42_control')
    for j, row in enumerate(x[:100]):
        control.predict(SimpleNamespace(seq_ix=887760, step_in_seq=j, need_prediction=j >= 99, state=row))
    control_cold = time.perf_counter() - start
    event('confirmed42_runtime_control_ready', seconds=round(control_cold, 1))
    historical = json.loads((OLD / '42_runtime.json').read_text())
    reference = historical['control_normalized_minutes'] - historical['cold_seconds'] / 60
    report_path = RUN / 'runtime_compare.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for family in (FAMILIES if families is None else families):
        net, cold, x = verify_one(family)
        nets = dict(confirmed42=control, selected=net)
        for name, value in nets.items():
            for j, row in enumerate(x):
                value.predict(SimpleNamespace(seq_ix=887759, step_in_seq=j, need_prediction=j >= 99, state=row))
        timing = {k: [] for k in nets}
        for repeat in range(9):
            for name in (('selected', 'confirmed42') if repeat % 2 else ('confirmed42', 'selected')):
                start = time.perf_counter()
                for j, row in enumerate(x):
                    nets[name].predict(SimpleNamespace(seq_ix=887740 + repeat, step_in_seq=j, need_prediction=j >= 99, state=row))
                timing[name].append((time.perf_counter() - start) / len(x) * 1e6)
        median = {k: float(np.median(v)) for k, v in timing.items()}
        paired = np.array(timing['selected']) / np.array(timing['confirmed42'])
        ratio = max(median['selected'] / median['confirmed42'], float(np.quantile(paired, .75)))
        minutes = reference * ratio + cold / 60
        item = dict(one_logical_cpu=chosen, one_blas_thread=True, no_training_or_evaluation_concurrency=True,
            paired_trials=9, control='Confirmed submission42.zip at0.65572', control_sha256=PARENT_SHA,
            cold_seconds=cold, control_cold_seconds=control_cold, microseconds_per_row=timing, median_us=median,
            paired_ratios=paired.tolist(), conservative_ratio_to_confirmed42=ratio,
            historical42_conservative_callback_minutes=reference, control_normalized_minutes=minutes,
            raw_current_host_minutes=median['selected'] * 39.4 / 60 + cold / 60,
            local_runtime_screen_passed=bool(minutes < 58.5),
            screen_rule='Historical confirmed42 callback minutes times max(median ratio, paired75th percentile), plus startup, below58.5minutes',
            limitation='Windows matched-control estimate; actual Linux scorer and I/O runtime unmeasured')
        write(RUN / f'{family}_runtime.json', item); report[family] = item
        write(RUN / 'runtime_compare.json', report)
        event('tree_runtime_result', candidate='submission' + family, minutes=minutes,
              ratio=ratio, passed=item['local_runtime_screen_passed'])
    process.cpu_affinity(allowed)


def package():
    runtime = json.loads((RUN / 'runtime_compare.json').read_text())
    holdout = json.loads((RUN / 'original_holdout_report.json').read_text())
    for family in FAMILIES:
        stage = ROOT / ('submission' + family)
        timing = runtime[family]
        assert timing['local_runtime_screen_passed'], (family, 'Runtime screen failed')
        manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
        for name, digest in manifest['hashes'].items():
            assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest
        proof = json.loads((RUN / f'{family}_stream_verification.json').read_text()); proof['runtime'] = timing
        write(stage / 'verification.json', proof)
        metadata = json.loads((stage / 'MODEL.json').read_text()); metadata.update(runtime=timing, original_holdout=holdout[family])
        write(stage / 'MODEL.json', metadata)
        files = manifest['files'] + ['MODEL.json', 'verification.json', 'ATTRIBUTION.md']
        archive = ROOT / ('submission' + family + '.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name in files:
                z.write(stage / name, name)
        assert archive.stat().st_size < 20_000_000
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        isolated = RUN / ('isolated_' + family + '_' + digest[:12]); isolated.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None; assert 'solution.py' in z.namelist(); z.extractall(isolated)
        report_path = RUN / f'{family}_isolation_report.json'
        subprocess.run([sys.executable, '-I', str(ROOT / 'submission22/helpers/verify_isolated.py'), str(isolated),
            str(RUN / f'{family}_isolation_inputs.npz'), str(report_path)], cwd=isolated, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        outcome = dict(archive=archive.name, bytes=archive.stat().st_size, sha256=digest,
            local_runtime_screen_passed=True, zip_crc='passed', standalone=json.loads(report_path.read_text()), public_score=None)
        write(RUN / f'{family}_final_outcome.json', outcome)
        event('tree_archive_verified', archive=archive.name, bytes=outcome['bytes'], sha256=digest,
              isolated_rows=outcome['standalone']['rows'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('export', 'references', 'verify', 'package'), required=True)
    parser.add_argument('--family', choices=tuple(FAMILIES))
    args = parser.parse_args(); setup(2)
    if args.stage == 'verify':
        verify_batch([args.family] if args.family else None)
    else:
        {'export': export, 'references': references, 'package': package}[args.stage]()
