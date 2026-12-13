"""Export root-level runtime payloads; verify independent streaming and ZIPs."""
from common import *
import ast, zipfile, importlib.util, subprocess, argparse
from types import SimpleNamespace


def export():
    from evaluate import Candidates
    frozen = json.loads((RUN / 'frozen_selection.json').read_text())
    audit = json.loads((RUN / 'audit_report.json').read_text())
    model = Candidates(frozen)
    source_archive = ROOT / 'submission37.zip'
    assert hashlib.sha256(source_archive.read_bytes()).hexdigest() == PARENT_SHA
    for family, selected in frozen.items():
        stage = ROOT / ('submission' + family)
        stage.mkdir(exist_ok=True)
        with zipfile.ZipFile(source_archive) as z:
            files = [n for n in z.namelist() if n.endswith(('.py', '.npz'))]
            for name in files:
                (stage / name).write_bytes(z.read(name))
        with np.load(stage / 'neural_weights.npz') as z:
            w = {k: z[k] for k in z.files}
        option = selected['option']
        source = (stage / 'solution.py').read_text()
        if option['kind'] == 'neural':
            net = model.nets[(family, option['name'])]
            state = net.state_dict()
            for dest, origin in (('project', 'project.weight'), ('bproject', 'project.bias'),
                                 ('out', 'out.weight'), ('bout', 'out.bias'),
                                 ('skip', 'skip.weight'), ('bskip', 'skip.bias')):
                value = state[origin].numpy().astype(np.float32)
                if dest in ('project', 'skip'):
                    value = np.pad(value, ((0, 0), (0, 6)))
                w[dest] = value
        elif option['kind'] == 'quadratic':
            qw = model.quadratics[option['name']]
            with np.load(RUN / '41_fit_statistics.npz') as z:
                pair = z['pair']
            w.update(quad_linear=qw['linear'], quad_diagonal=np.diagonal(qw['matrix'], axis1=1, axis2=2).copy(),
                quad_pairs=pair.astype(np.float32), quad_interaction=2 * qw['matrix'][:, pair[0], pair[1]],
                quad_bias=qw['bias'], quad_blend=np.full(2, option['blend'], np.float32))
            extra = ('quad_linear', 'quad_diagonal', 'quad_pairs', 'quad_interaction', 'quad_bias', 'quad_blend')
            source = extend_weights(source, extra)
            marker = '\n\n_CLASSES={}'
            assert source.count(marker) == 1
            source = source.replace(marker, '''
    for k in range(2):
        correction=quad_bias[k]
        for j in range(64):
            correction+=quad_linear[k,j]*h[j]+quad_diagonal[k,j]*h[j]*h[j]
        for j in range(quad_pairs.shape[1]):
            correction+=quad_interaction[k,j]*h[np.int32(quad_pairs[0,j])]*h[np.int32(quad_pairs[1,j])]
        result[k]+=quad_blend[k]*correction
''' + marker)
        else:
            count = option['trees']
            features = np.zeros((2, count, 7), np.float32)
            thresholds = np.zeros_like(features)
            leaves = np.zeros((2, count, 8), np.float64)
            for k, tree_model in enumerate(model.forests):
                for t, tree in enumerate(tree_model.dump_model(num_iteration=count)['tree_info']):
                    def add(node, i, depth):
                        if depth == 3:
                            assert 'leaf_value' in node
                            leaves[k, t, i - 7] = node['leaf_value']
                        elif 'leaf_value' in node:
                            add(node, 2 * i + 1, depth + 1)
                            add(node, 2 * i + 2, depth + 1)
                        else:
                            assert node['decision_type'] == '<='
                            features[k, t, i] = node['split_feature']
                            thresholds[k, t, i] = math.floor(float(node['threshold']) * 1024)
                            add(node['left_child'], 2 * i + 1, depth + 1)
                            add(node['right_child'], 2 * i + 2, depth + 1)
                    add(tree['tree_structure'], 0, 0)
            w.update(forest_features=features, forest_thresholds=thresholds, forest_leaves=leaves,
                     forest_blend=np.full(2, option['blend'], np.float32))
            source = extend_weights(source, ('forest_features', 'forest_thresholds', 'forest_leaves', 'forest_blend'))
            assert source.count('z,h,joint,delta,skip=state') == 1
            source = source.replace('z,h,joint,delta,skip=state', 'z,h,joint,delta,skip,hquant=state')
            source = source.replace('(928,64,128,2,2)', '(928,64,128,2,2,128)')
            source = source.replace('np.ascontiguousarray(z[k],np.float32) for k in NAMES',
                "np.ascontiguousarray(z[k],np.float64 if k=='forest_leaves' else np.float32) for k in NAMES")
            marker = '\n\n_CLASSES={}'
            assert source.count(marker) == 1
            source = source.replace(marker, '''
    for j in range(128):
        hquant[j]=np.rint(joint[j]*np.float32(1024))
    for k in range(2):
        correction=np.float64(0)
        for t in range(forest_features.shape[1]):
            node=0
            for depth in range(3):
                feature=np.int32(forest_features[k,t,node])
                node=2*node+1+np.int32(hquant[feature]>forest_thresholds[k,t,node])
            correction+=forest_leaves[k,t,node-7]
        result[k]+=forest_blend[k]*np.float32(correction)
''' + marker)
        np.savez_compressed(stage / 'neural_weights.npz', **w)
        (stage / 'solution.py').write_text(source, encoding='utf-8')
        for name in files:
            if name.endswith('.py'):
                ast.parse((stage / name).read_text(), feature_version=(3, 11))
        for name in files:
            if name not in ('solution.py', 'neural_weights.npz'):
                with zipfile.ZipFile(source_archive) as z:
                    assert (stage / name).read_bytes() == z.read(name), name
        write(stage / 'MODEL.json', dict(candidate='submission' + family, approach=FAMILIES[family],
            source_archive='submission37.zip', source_sha256=PARENT_SHA, source_reported_public_score=.65566,
            selection=selected, audit=audit[family], public_score=None,
            training=json.loads((RUN / f'{family}_complete.json').read_text()) if family != '38' else dict(training='Average existing fit-only EMA checkpoints; no new labels'),
            unchanged_backbone_weights=True, no_inference_targets_or_mask=True, external_data_or_weights=False,
            validation_limitations='Historical validation reuse and inherited original-holdout exposure; actual public gain and Linux runtime unknown'))
        (stage / 'ATTRIBUTION.md').write_text('Trained only on the supplied competition data. Frozen backbone from submission37. The inherited state-space model follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Mathematical cubic activation tables contain no external data.\n')
        manifest = dict(files=files, hashes={n: hashlib.sha256((stage / n).read_bytes()).hexdigest() for n in files})
        write(RUN / f'{family}_runtime_manifest.json', manifest)
        event('payload_exported', candidate='submission' + family, option=option)


def extend_weights(source, extra):
    names = "'old_weight','new_weight')"
    unpack = 'linear,blinear,old_weight,new_weight=weights'
    assert source.count(names) == 1 and source.count(unpack) == 1
    source = source.replace(names, "'old_weight','new_weight'," + ','.join(repr(v) for v in extra) + ')')
    source = source.replace(unpack, 'linear,blinear,old_weight,new_weight,' + ','.join(extra) + '=weights')
    return source


def references():
    from evaluate import Candidates
    from submission28.helpers.prepare import Frozen
    from submission22.helpers.core import pack
    from submission28.helpers.core import Reader
    selected = json.loads((RUN / 'frozen_selection.json').read_text())
    model = Candidates(selected)
    frozen = Frozen()
    reader = Reader('valid')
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
        np.savez(path, x=x, y=y, mask=mask, expected=np.array(predictions[:5]), reference37=predictions[-2])
        event('independent_reference_ready', group=g, rows=len(x), candidates=5)


def load_native(stage, alias):
    for name in ('solution', 'parent23', 'parent14', 'backbone', 'legacy_gru', 'temporal_net', 'spectral_net', 'fast_activations'):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(stage))
    try:
        spec = importlib.util.spec_from_file_location(alias, stage / 'solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:
        sys.path.pop(0)


def verify(family):
    import psutil
    process = psutil.Process()
    allowed = process.cpu_affinity()
    chosen = 0 if 0 in allowed else allowed[0]
    process.cpu_affinity([chosen])
    threadpool_limits(1)
    index = list(FAMILIES).index(family)
    stage = ROOT / ('submission' + family)
    manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
    for name, digest in manifest['hashes'].items():
        assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest
    torch.set_flush_denormal(False)
    start = time.perf_counter()
    net = load_native(stage, 'verify_' + family)
    reports = []
    repeated = None
    isolated = None
    cold = None
    for g in (1, 2, 101, 1001):
        with np.load(RUN / f'independent_{g}.npz') as z:
            x, y, mask, expected = z['x'], z['y'], z['mask'], z['expected'][index]
            ref37 = z['reference37']
        actual = np.zeros_like(expected)
        for j, row in enumerate(x):
            p = net.predict(SimpleNamespace(seq_ix=g, step_in_seq=j, need_prediction=j >= 99, state=row))
            if g == 1 and j == 99:
                cold = time.perf_counter() - start
                event('native_cold_ready', candidate='submission' + family, seconds=round(cold, 1))
            if j < 99:
                assert p is None
            else:
                assert p.shape == (2,) and p.dtype == np.float32 and np.isfinite(p).all()
                actual[j] = p
        error = abs(actual[99:] - expected[99:])
        large = float(np.any(error > 3e-4, axis=1).mean())
        assert large < .005, (family, g, large)
        keep = mask & (np.arange(len(x)) >= 99)
        impact = score(moments(y[keep], actual[keep])) - score(moments(y[keep], expected[keep]))
        assert abs(impact).max() < 2e-5, (family, g, impact)
        changed_fraction = float(np.any(abs(actual[99:] - ref37[99:]) > 1e-6, axis=1).mean())
        assert changed_fraction > .5, (family, 'Not a distinct prediction model')
        report = dict(group=g, rows=len(x), max_error=float(error.max()),
                      error_over_3e_4_fraction=large, target_metric_delta=impact.tolist(),
                      changed_prediction_fraction_vs37=changed_fraction)
        reports.append(report)
        event('native_stream_verified', candidate='submission' + family, **report)
        if repeated is None:
            repeated = (x[:1500].copy(), actual[:1500].copy())
        if g == 101:
            isolated = (x.copy(), actual.copy())
    for j, row in enumerate(repeated[0]):
        need = j >= 99 and j % 3 != 0
        p = net.predict(SimpleNamespace(seq_ix=989812, step_in_seq=j, need_prediction=need, state=row))
        if need:
            np.testing.assert_array_equal(p, repeated[1][j])
        else:
            assert p is None
    x, expected = isolated
    changed = x.copy()
    changed[768:] = np.random.default_rng(421066).normal(size=changed[768:].shape)
    for j, row in enumerate(changed[:1500]):
        p = net.predict(SimpleNamespace(seq_ix=989811, step_in_seq=j, need_prediction=j >= 99, state=row))
        if 99 <= j < 768:
            np.testing.assert_array_equal(p, expected[j])
    np.savez(RUN / f'{family}_isolation_inputs.npz', x=x, expected=expected)
    proof = dict(candidate='submission' + family, independent_streaming_rows=80000, sequences=reports,
        reset_repeatability='bitexact', skipped_prediction_state_updates='bitexact', causal_prefix='bitexact',
        python311_syntax='passed', all_runtime_manifest_hashes_match=True,
        no_inference_scoring_mask_or_targets=True, seconds=time.perf_counter() - start)
    write(RUN / f'{family}_stream_verification.json', proof)
    event('native_verification_complete', candidate='submission' + family, seconds=round(proof['seconds'], 1))
    control_start = time.perf_counter()
    control = load_native(ROOT / 'submission26', 'timing_control_' + family)
    for j, row in enumerate(x[:100]):
        control.predict(SimpleNamespace(seq_ix=989810, step_in_seq=j, need_prediction=j >= 99, state=row))
    control_cold = time.perf_counter() - control_start
    event('runtime_control_ready', candidate='submission' + family, seconds=round(control_cold, 1))
    timing = {'public26': [], 'selected': []}
    nets = dict(public26=control, selected=net)
    for repeat in range(3):
        for name in (('selected', 'public26') if repeat % 2 else ('public26', 'selected')):
            begin = time.perf_counter()
            for j, row in enumerate(x):
                nets[name].predict(SimpleNamespace(seq_ix=989800 + repeat, step_in_seq=j, need_prediction=j >= 99, state=row))
            timing[name].append((time.perf_counter() - begin) / len(x) * 1e6)
    median = {k: float(np.median(v)) for k, v in timing.items()}
    paired = np.array(timing['selected']) / np.array(timing['public26'])
    ratio = max(median['selected'] / median['public26'], float(np.quantile(paired, .75)))
    historic = json.loads((ROOT / 'runs/v26_dense_neural/runtime_serial.json').read_text())
    reference = max(historic['raw_callback_minutes'], historic['paired_control_callback_minutes'])
    normalized = reference * ratio + cold / 60
    report = dict(one_logical_cpu=chosen, one_blas_thread=True, no_training_or_audit_concurrency=True,
        microseconds_per_row=timing, median_us=median, cold_seconds=cold, control_cold_seconds=control_cold,
        paired_ratios=paired.tolist(), conservative_ratio_to_confirmed26=ratio,
        historical_conservative_parent_callback_minutes=reference, control_normalized_minutes=normalized,
        raw_current_host_minutes=median['selected'] * 39.4 / 60 + cold / 60,
        local_runtime_screen_passed=bool(ratio <= 1. and normalized < 58.5),
        screen_rule='No slower than confirmed26 using max(ratio of medians,paired75th percentile); calibrated callbacks plus measured startup below58.5minutes',
        limitation='Windows matched-control estimate; actual Linux scorer and I/O runtime unmeasured')
    write(RUN / f'{family}_runtime.json', report)
    combined = {}
    for key in FAMILIES:
        path = RUN / f'{key}_runtime.json'
        if path.exists():
            combined[key] = json.loads(path.read_text())
    write(RUN / 'runtime_compare.json', combined)
    event('runtime_result', candidate='submission' + family, **report)
    process.cpu_affinity(allowed)


def package(family, experimental=False):
    stage = ROOT / ('submission' + family)
    timing = json.loads((RUN / 'runtime_compare.json').read_text())[family]
    passed = timing['local_runtime_screen_passed']
    assert passed or (experimental and family == '41' and timing['control_normalized_minutes'] < 60), (family, 'Runtime screen failed')
    manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
    for name, digest in manifest['hashes'].items():
        assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest
    proof = json.loads((RUN / f'{family}_stream_verification.json').read_text())
    proof['runtime'] = timing
    write(stage / 'verification.json', proof)
    metadata = json.loads((stage / 'MODEL.json').read_text())
    if 'runtime_quadratic_implementation' in metadata:
        layout = metadata.get('runtime_layout_optimization', {})
        if 'coefficient_npz_hashes_unchanged' in layout:
            layout['coefficient_npz_hashes_at_layout_stage'] = layout.pop('coefficient_npz_hashes_unchanged')
    metadata['runtime'] = timing
    metadata['deployment_classification'] = 'Passed local runtime screen' if passed else 'Experimental: below60minute estimate, failed58.5minute reserve/no-slower-than26screen'
    metadata['original_unmasked_holdout'] = json.loads((RUN / 'original_holdout_report.json').read_text())[family]
    write(stage / 'MODEL.json', metadata)
    files = manifest['files'] + ['MODEL.json', 'ATTRIBUTION.md', 'verification.json']
    archive = ROOT / ('submission' + family + ('.zip' if passed else '_experimental.zip'))
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in files:
            z.write(stage / name, name)
    assert archive.stat().st_size < 20_000_000
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    isolated = RUN / ('isolated_' + family + '_' + digest[:12])
    isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert 'solution.py' in z.namelist()
        z.extractall(isolated)
    report_path = RUN / f'{family}_isolation_report.json'
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    subprocess.run([sys.executable, '-I', str(ROOT / 'submission22/helpers/verify_isolated.py'),
        str(isolated), str(RUN / f'{family}_isolation_inputs.npz'), str(report_path)],
        cwd=isolated, check=True, creationflags=flags)
    report = dict(archive=archive.name, sha256=digest, bytes=archive.stat().st_size,
        local_runtime_screen_passed=passed, experimental_runtime_risk=not passed,
        standalone=json.loads(report_path.read_text()), zip_crc='passed', public_score=None)
    write(RUN / f'{family}_final_outcome.json', report)
    event('archive_verified', **report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('export', 'references', 'verify', 'package'), required=True)
    parser.add_argument('--family', choices=tuple(FAMILIES))
    parser.add_argument('--experimental', action='store_true')
    args = parser.parse_args()
    setup(2)
    if args.stage == 'export':
        export()
    elif args.stage == 'references':
        references()
    elif args.stage == 'verify':
        verify(args.family)
    else:
        package(args.family, args.experimental)
