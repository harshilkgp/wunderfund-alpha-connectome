"""Verify and package the faster compiled callbacks, preserving ONNX fallbacks."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import ast
import hashlib
import json
import shutil
import time
import zipfile
import numpy as np
import onnx
from onnx import numpy_helper
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission3.helpers.package_v4 import load
from utils import DataPoint, FEATURE_COLUMNS, weighted_pearson

RUN = ROOT/'runs/selection_v4'

def export_weights(name, stage):
    stage.mkdir(exist_ok=True)
    w = {v.name:numpy_helper.to_array(v) for v in onnx.load(ROOT/name/'model.onnx').graph.initializer}
    arrays = {}
    for i, ids in enumerate(((163,164,165),(183,184,185))):
        for key, index in zip(('w','r','b'),ids):
            arrays[key+str(i)] = w['onnx::GRU_'+str(index)][0].copy()
    arrays.update(base_w=w['onnx::MatMul_186'].T.copy(),base_b=w['reg_head.bias'],
                  projection=w['extra_projection'].T.copy(),coef=w['trained_readout'].T.copy(),
                  powers=w['output_power'],scales=w['output_scale'])
    for i in range(3):
        arrays['head'+str(i)] = w['head_w'+str(i)].T.copy()
        arrays['bias'+str(i)] = w['head_b'+str(i)]
    np.savez(stage/'weights.npz',**arrays)

def main():
    threadpool_limits(1)
    import psutil
    psutil.Process().cpu_affinity([0])
    pf = pq.ParquetFile(ROOT/'datasets/valid.parquet')
    summaries = {}
    for name in ('submission4','submission5'):
        stage = RUN/(name+'_compiled')
        export_weights(name, stage)
        shutil.copy2(ROOT/'submission3/helpers/compiled_solution.py',stage/'solution.py')
        compiled = load(stage/'solution.py',name+'_compiled_check')
        # JIT before timed runs. Compilation still counts in the actual platform budget.
        start = time.perf_counter()
        compiled.predict(DataPoint(-1,0,False,np.zeros(112,np.float32)))
        compile_seconds = time.perf_counter()-start
        reference = load(ROOT/name/'solution.py',name+'_onnx_check')
        max_error = 0.
        timings = {'compiled':[], 'onnx':[]}
        scored_y, scored_c, scored_o = [], [], []
        stored = None
        groups = (0,1,100,101,468,935,1406,1872)
        for group in groups:
            tab = pf.read_row_group(group,use_threads=False)
            x = np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
            actual = np.zeros((20000,2),np.float32)
            expected = np.zeros_like(actual)
            # Alternate order to reduce systematic timing bias.
            pairs = [('compiled',compiled,actual),('onnx',reference,expected)]
            if group%2: pairs.reverse()
            for label, model, values in pairs:
                cpu = time.process_time()
                wall = time.perf_counter()
                for step,row in enumerate(x):
                    result = model.predict(DataPoint(group,step,step>=99,row))
                    if step < 99: assert result is None
                    else:
                        assert result.shape == (2,) and result.dtype == np.float32 and np.isfinite(result).all()
                        values[step] = result
                timings[label].append(dict(wall_us=(time.perf_counter()-wall)*50,
                                           cpu_us=(time.process_time()-cpu)*50))
            np.testing.assert_allclose(actual[99:],expected[99:],atol=1e-4,rtol=1e-4)
            max_error = max(max_error,float(np.max(np.abs(actual[99:]-expected[99:]))))
            mask = tab['need_prediction'].to_numpy() & tab['is_scored'].to_numpy()
            y = np.column_stack([tab[c].to_numpy() for c in ('t0','t1')]).astype(np.float32)
            scored_y.append(y[mask]); scored_c.append(actual[mask]); scored_o.append(expected[mask])
            if group == 0: stored = (x.copy(),actual.copy())
            print(json.dumps(dict(candidate=name,group=group,max_error=max_error)),flush=True)
        for step,row in enumerate(stored[0][:1000]):
            value = compiled.predict(DataPoint(0,step,step>=99,row))
            if step>=99: np.testing.assert_array_equal(value,stored[1][step])
        y,c,o = map(np.concatenate,(scored_y,scored_c,scored_o))
        scores = dict(compiled=[weighted_pearson(y[:,k],c[:,k]) for k in range(2)],
                      onnx=[weighted_pearson(y[:,k],o[:,k]) for k in range(2)])
        assert np.max(np.abs(np.array(scores['compiled'])-scores['onnx'])) < 1e-6
        verification = dict(rows_checked=160000,groups=list(groups),max_absolute_error_vs_onnx=max_error,
                            sample_scores=scores, warmup_reset_determinism='passed',
                            numba_version='0.67.0',jit_seconds=compile_seconds,cpu_core=0,
                            timings=timings,runtime_note='Local Windows CPU-only estimate, excludes data reading; server runtime remains unverified.')
        for label in timings:
            median = {key:float(np.median([r[key] for r in timings[label]])) for key in ('wall_us','cpu_us')}
            verification[label] = dict(median,projected_test_minutes=median['wall_us']*39.4/60)
        metadata = json.loads((ROOT/name/'MODEL.json').read_text())
        metadata['inference'] = 'Numba compiled float32 GRU with identical readout/head coefficients; hidden magnitudes below 1e-30 flushed to zero; no fastmath'
        metadata['dependencies'] = ['numpy','scipy','numba==0.67.0','threadpoolctl']
        metadata['validation_note'] = 'Full validation scores use saved model predictions, verified against streaming ONNX on 80,000 rows and compiled inference on 160,000 additional comparisons.'
        (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
        (stage/'verification.json').write_text(json.dumps(verification,indent=2))
        ast.parse((stage/'solution.py').read_text(),feature_version=(3,11))
        # Keep both implementations available without changing the original ZIPs.
        output = ROOT/(name+'_fast.zip')
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
            for f in ('solution.py','weights.npz','MODEL.json','verification.json'): archive.write(stage/f,f)
        assert output.stat().st_size<20000000
        isolated = RUN/(name+'_fast_isolated')
        isolated.mkdir(exist_ok=True)
        with zipfile.ZipFile(output) as archive:
            assert archive.testzip() is None
            archive.extractall(isolated)
        independent = load(isolated/'solution.py',name+'_fast_isolated')
        for step,row in enumerate(stored[0][:1000]):
            value = independent.predict(DataPoint(0,step,step>=99,row))
            if step>=99: np.testing.assert_array_equal(value,stored[1][step])
        summaries[name] = dict(verification=verification,bytes=output.stat().st_size,
                               sha256=hashlib.sha256(output.read_bytes()).hexdigest(),isolated_zip='passed')
        print(json.dumps({name:summaries[name]},indent=2),flush=True)
    (RUN/'compiled_report.json').write_text(json.dumps(summaries,indent=2))

if __name__ == '__main__': main()
