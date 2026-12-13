"""Export selected readouts from existing full-data weights, without PyTorch.

Validate against independent batch features and saved full-validation outputs,
then verify the ZIP in isolation. Preserves all previous submissions.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ast
import hashlib
import importlib.util
import json
import shutil
import time
import zipfile
import numpy as np
import onnx
from onnx import helper, numpy_helper
from threadpoolctl import threadpool_limits
from submission3.helpers.refine_features import initialize, prepare, extra_features
from utils import DataPoint, weighted_pearson

RUN = ROOT/'runs/selection_v4'

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()

def shape_output(p, configs):
    result = np.empty_like(p)
    for k, cfg in enumerate(configs):
        result[:, k] = cfg['scale']*np.sign(p[:, k])*np.abs(p[:, k])**cfg['power']
    return result

def export(destination, configs, transforms, readouts, weights):
    model = onnx.load(ROOT/'submission3/model.onnx')
    coef = np.empty((625, 2), np.float32)
    for k, cfg in enumerate(configs):
        lb = cfg['linear_blend']
        coef[:, k] = ((1-lb)*transforms['coef'][:, k] + lb*readouts[cfg['source'].removeprefix('linear_')][:, k])*cfg.get('linear_scale', 1.)
    multipliers = np.array([2*c['head_blend'] for c in configs], np.float32)
    replacements = {'trained_readout':coef, 'head_w2':weights['head_w2']*multipliers,
                    'head_b2':weights['head_b2']*multipliers}
    for init in model.graph.initializer:
        if init.name in replacements:
            init.CopyFrom(numpy_helper.from_array(replacements[init.name], init.name))
    for node in model.graph.node:
        for i, name in enumerate(node.output):
            if name == 'prediction': node.output[i] = 'raw_prediction'
    for name, values in [('output_power', [c['power'] for c in configs]),
                         ('output_scale', [c['scale'] for c in configs])]:
        model.graph.initializer.append(numpy_helper.from_array(np.array(values, np.float32), name))
    for op, inputs, output in [('Abs', ['raw_prediction'], 'absolute_prediction'),
                               ('Pow', ['absolute_prediction', 'output_power'], 'powered_prediction'),
                               ('Sign', ['raw_prediction'], 'prediction_sign'),
                               ('Mul', ['powered_prediction', 'prediction_sign'], 'signed_prediction'),
                               ('Mul', ['signed_prediction', 'output_scale'], 'prediction')]:
        model.graph.node.append(helper.make_node(op, inputs, [output]))
    onnx.checker.check_model(model)
    onnx.save(model, destination)
    return coef

def package():
    threadpool_limits(1)
    transforms = initialize()
    readouts = dict(np.load(ROOT/'runs/uncompressed_v3/readouts.npz'))
    old_model = onnx.load(ROOT/'submission3/model.onnx')
    weights = {i.name:numpy_helper.to_array(i).copy() for i in old_model.graph.initializer}
    cached = dict(np.load(ROOT/'runs/refinement_v3/validation_predictions.npz'))
    report = json.loads((RUN/'validation_report.json').read_text())
    for name in ('refinement_v3', 'uncompressed_v3'):
        coverage = json.loads((ROOT/'runs'/name/'training_coverage.json').read_text())
        assert coverage['all_training_sequences'] and coverage['sequences'] == 10607
    with np.load(ROOT/'runs/uncompressed_v3/training_stats.npz') as stats:
        assert np.array_equal(np.sort(stats['groups']), np.arange(10607))
    chosen = report['candidates']['nonlinear']
    assert chosen['full']['gain_vs_submission3'] > 0 and chosen['audit']['gain_vs_submission3'] > 0
    conservative = [dict(source='linear_ridge_0.1', linear_blend=1., linear_scale=1.25,
                         head_blend=.5, scale=1., power=1.),
                    dict(source='linear_ridge_1e-05', linear_blend=0., linear_scale=1.,
                         head_blend=1., scale=1., power=1.)]
    all_summaries = {}
    # Features and head weights remain training-only; these are inference settings.
    for folder, configs in [('submission4', chosen['targets']), ('submission5', conservative)]:
        stage = ROOT/folder
        stage.mkdir(exist_ok=True)
        shutil.copy2(ROOT/'submission3/solution.py', stage/'solution.py')
        np.save(stage/'projection.npy', transforms['projection'])
        coef = export(stage/'model.onnx', configs, transforms, readouts, weights)
        prediction = np.empty_like(cached['reference'])
        for k, cfg in enumerate(configs):
            lb = cfg['linear_blend']
            prediction[:, k] = ((1-lb)*cached['reference'][:, k] + lb*cached[cfg['source']][:, k])*cfg.get('linear_scale',1.)
            prediction[:, k] += cfg['head_blend']*(cached['head'][:, k]-cached['reference'][:, k])
        prediction = shape_output(prediction, configs)
        scores = {}
        previous = json.loads((ROOT/'submission3/MODEL.json').read_text())['validation']['candidates']['combo_head']
        for split, mask in [('selection', cached['group']%2 == 0), ('audit',cached['group']%2 == 1),
                            ('full',np.ones(len(prediction),bool))]:
            pair = [weighted_pearson(cached['y'][mask,k], prediction[mask,k]) for k in range(2)]
            scores[split] = dict(t0=pair[0], t1=pair[1], mean=float(np.mean(pair)),
                                 gain_vs_submission3=float(np.mean(pair)-np.mean(previous[split])))
        assert scores['full']['gain_vs_submission3'] > 0 and scores['audit']['gain_vs_submission3'] > 0
        callback = load(stage/'solution.py', folder)
        maximum = 0.
        cache_error = 0.
        stored = None
        elapsed = 0.
        for group in (0, 1, 100, 101):
            data = prepare(group, ROOT/'datasets/valid.parquet', transforms, False)
            # Compute the residual directly from exported layer weights, independently
            # of the deployment graph and the saved validation prediction cache.
            raw = np.concatenate([data['raw_features'], extra_features(data['x'], transforms['projection'])], axis=1)
            h = np.maximum(raw@weights['head_w0']+weights['head_b0'], 0)
            h = np.maximum(h@weights['head_w1']+weights['head_b1'], 0)
            correction = 2*(h@weights['head_w2']+weights['head_b2'])
            expected = data['raw_features']@coef
            expected += correction*np.array([c['head_blend'] for c in configs], np.float32)
            expected = shape_output(expected, configs)
            cached_group = cached['group'] == group
            np.testing.assert_array_equal(data['y'][data['mask']], cached['y'][cached_group])
            difference = float(np.max(np.abs(expected[data['mask']]-prediction[cached_group])))
            cache_error = max(cache_error, difference)
            np.testing.assert_allclose(expected[data['mask']], prediction[cached_group], atol=2e-4, rtol=2e-4)
            actual = np.zeros_like(expected)
            start = time.perf_counter()
            for step, x in enumerate(data['x']):
                value = callback.predict(DataPoint(group, step, step >= 99, x))
                if step < 99: assert value is None
                else:
                    assert value.shape == (2,) and value.dtype == np.float32 and np.isfinite(value).all()
                    actual[step] = value
            elapsed += time.perf_counter()-start
            np.testing.assert_allclose(actual[99:], expected[99:], atol=3e-4, rtol=3e-4)
            maximum = max(maximum, float(np.max(np.abs(actual[99:]-expected[99:]))))
            if group == 0: stored = (data['x'].copy(), actual.copy())
        # Return to a previously seen ID after other sequences: it must reset.
        for step, x in enumerate(stored[0][:1000]):
            value = callback.predict(DataPoint(0, step, step >= 99, x))
            if step >= 99: np.testing.assert_array_equal(value, stored[1][step])
        # A separate instance must produce bit-identical predictions.
        independent = load(stage/'solution.py', folder+'_repeat')
        for step, x in enumerate(stored[0][:1000]):
            value = independent.predict(DataPoint(0, step, step >= 99, x))
            if step >= 99: np.testing.assert_array_equal(value, stored[1][step])
        verification = dict(rows_checked=80000, max_batch_stream_error=maximum,
                            max_validation_cache_error=cache_error, warmup_reset_determinism='passed',
                            microseconds_per_row=elapsed/80000*1e6,
                            local_projected_test_minutes=elapsed/80000*39400000/60,
                            runtime_note='Windows measurement includes callback and shape checks, excludes data loading; Linux runtime unverified.')
        metadata = dict(candidate=folder, method='Target-specific readout blending and fixed signed-power output calibration of full-data trained weights',
                        targets=configs, validation=scores, validation_sequences=1873, scored_rows=len(prediction),
                        selection='even validation groups; odd groups audit settings',
                        caveat='Validation was used in prior experiments; audit is not a new untouched test. Public and private scores unknown.',
                        training='Existing supplied GRU, full-data ridge and residual-head training; no new backbone training',
                        source_model_sha256=hashlib.sha256((ROOT/'submission3/model.onnx').read_bytes()).hexdigest())
        (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
        (stage/'verification.json').write_text(json.dumps(verification,indent=2))
        ast.parse((stage/'solution.py').read_text(), feature_version=(3,11))
        output = ROOT/(folder+'.zip')
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
            for filename in ('solution.py','model.onnx','projection.npy','MODEL.json','verification.json'):
                archive.write(stage/filename,filename)
        assert output.stat().st_size < 20000000
        # Extract into a persistent, auditable isolation directory.
        isolated = RUN/(folder+'_isolated')
        isolated.mkdir(exist_ok=True)
        with zipfile.ZipFile(output) as archive:
            assert archive.testzip() is None
            archive.extractall(isolated)
        isolated_callback = load(isolated/'solution.py', folder+'_isolated')
        for step, x in enumerate(stored[0][:1000]):
            value = isolated_callback.predict(DataPoint(0,step,step >= 99,x))
            if step >= 99: np.testing.assert_array_equal(value,stored[1][step])
        summary = dict(validation=scores, verification=verification, bytes=output.stat().st_size,
                       sha256=hashlib.sha256(output.read_bytes()).hexdigest(), isolated_zip='passed')
        all_summaries[folder] = summary
        print(json.dumps({folder:summary},indent=2),flush=True)
    (RUN/'package_report.json').write_text(json.dumps(all_summaries,indent=2))

if __name__ == '__main__':
    package()
