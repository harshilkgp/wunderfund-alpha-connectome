"""Package only a measured improvement and check streaming equivalence."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import time
import zipfile
import numpy as np
import onnx
from onnx import numpy_helper
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from utils import DataPoint, weighted_pearson
from submission2.helpers.improve_model import ROOT, RUN, backbone, extract, read_group
from submission2.helpers.fuse_readout import fuse


def build(pilot=False):
    report=json.loads((RUN/'validation_report.json').read_text())
    coverage=json.loads((RUN/'training_coverage.json').read_text())
    chosen=report['chosen']
    if not pilot:
        assert coverage['all_training_sequences'], 'Full training coverage is required'
        assert report['validation_sequences']==1873, 'Full validation is required'
    assert np.mean(chosen['audit'])>np.mean(report['baseline']['audit']), 'No audit improvement'
    assert np.mean(chosen['full'])>np.mean(report['baseline']['full']), 'No overall improvement'
    stage=RUN/('pilot_submission' if pilot else 'submission')
    stage.mkdir(exist_ok=True)
    graph=onnx.load(ROOT/'baseline/baseline.onnx')
    weights={v.name:numpy_helper.to_array(v) for v in graph.graph.initializer}
    coef=np.zeros((625,2),np.float32)
    with np.load(RUN/'readouts.npz') as models:
        for k in range(2):
            config=chosen['targets'][f't{k}'] if 'targets' in chosen else chosen
            coef[:,k]=models[config['readout']][:,k]*config['blend']
            coef[0,k]+=(1-config['blend'])*weights['reg_head.bias'][k]
            coef[113:241,k]+=(1-config['blend'])*weights['onnx::MatMul_186'][:,k]
            coef[:,k]*=config['scale']
    fuse(ROOT/'baseline/baseline.onnx',stage/'model.onnx',coef)
    shutil.copy2(ROOT/'submission2/helpers/fused_solution.py',stage/'solution.py')
    (stage/'MODEL.json').write_text(json.dumps({'training':coverage,'validation':{
        'baseline':report['baseline'],'chosen':chosen,
        'sequences':report['validation_sequences'],'scored_rows':report['scored_rows']},
        'model':'Frozen supplied GRU with new weighted ridge causal temporal readout',
        'test_score':'unknown; must be evaluated by competition platform'},indent=2))
    return stage,coef


def verify(stage,coef):
    spec=importlib.util.spec_from_file_location('candidate_solution',stage/'solution.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.PredictionModel()
    batch_session=backbone()
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet')
    max_error=0.0
    total_seconds=0.0
    samples=[]
    for group in (0,1):
        table,seq,need,x,y=read_group(pf,group)
        f,base=extract(batch_session,x)
        expected=f@coef
        actual=np.zeros_like(expected)
        start=time.perf_counter()
        for step in range(len(x)):
            value=model.predict(DataPoint(seq,step,bool(need[step]),x[step]))
            if not need[step]:
                assert value is None
            else:
                assert value.shape==(2,) and np.isfinite(value).all()
                actual[step]=value
        total_seconds+=time.perf_counter()-start
        error=float(np.max(np.abs(actual[need]-expected[need])))
        max_error=max(max_error,error)
        np.testing.assert_allclose(actual[need],expected[need],rtol=0.0001,atol=0.0001)
        samples.append((seq,need,x,actual))
    # Repeat after crossing a sequence boundary: resets and deterministic output.
    seq,need,x,actual=samples[0]
    for step in range(1000):
        value=model.predict(DataPoint(seq,step,bool(need[step]),x[step]))
        if need[step]:
            np.testing.assert_array_equal(value,actual[step])
    from baseline.solution import PredictionModel as Baseline
    baseline=Baseline()
    baseline_start=time.perf_counter()
    for seq,need,x,_ in samples:
        for step in range(len(x)):
            value=baseline.predict(DataPoint(seq,step,bool(need[step]),x[step]))
            if need[step]:
                assert value.shape==(2,) and np.isfinite(value).all()
    baseline_seconds=time.perf_counter()-baseline_start
    report={'max_batch_stream_absolute_difference':max_error,
            'checked_rows':40000,'warmup_reset_determinism':'passed',
            'microseconds_per_row':total_seconds/40000*1e6,
            'projected_39_4_million_rows_minutes':total_seconds/40000*39400000/60,
            'baseline_microseconds_per_row':baseline_seconds/40000*1e6,
            'relative_time_vs_baseline':total_seconds/baseline_seconds,
            'timing_note':'local machine estimate; excludes platform data-loading overhead'}
    (stage/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    threadpool_limits(limits=1)
    stage,coef=build(args.pilot)
    verify(stage,coef)
    output=RUN/'pilot_submission.zip' if args.pilot else ROOT/'submission.zip'
    if output.exists() and not args.pilot:
        backup=ROOT/'submission_previous.zip'
        if backup.exists():
            backup=ROOT/f'submission_previous_{time.time_ns()}.zip'
        shutil.copy2(output,backup)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in ['solution.py','model.onnx','MODEL.json','verification.json']:
            archive.write(stage/name,name)
    assert output.stat().st_size<=20000000
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert 'solution.py' in archive.namelist()
    print(json.dumps({'zip':str(output),'bytes':output.stat().st_size}),flush=True)
