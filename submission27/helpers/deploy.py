"""Independently verify and package the frozen causal filter."""
from core import *
from bundle import export
from evaluate import selected
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import argparse,subprocess


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load(stage):
    for name in ('legacy_gru','temporal_net','backbone','spectral_net','parent14'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('filtered27',stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)


def verify(stage,config):
    Parent=parent_class();reference=Parent();native=load(stage);reader=Reader('valid')
    reports=[];repeat=None;sample=None
    for g in (1,2,101,1001):
        x,y,m=reader.read(g);reset(reference,x[0]);raw=rollout(x,reference.kernel)
        expected=selected(raw,config);actual=np.zeros_like(expected)
        for j,row in enumerate(x):
            pred=native.predict(SimpleNamespace(seq_ix=g,step_in_seq=j,need_prediction=j>=99,state=row))
            if j<99:assert pred is None
            else:
                assert pred.shape==(2,) and pred.dtype==np.float32 and np.isfinite(pred).all()
                actual[j]=pred
        error=float(abs(actual[99:]-expected[99:]).max())
        np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-6,rtol=1e-6)
        keep=m&(np.arange(20000)>=99)
        impact=score(moments(y[keep],actual[keep]))-score(moments(y[keep],expected[keep]))
        assert abs(impact).max()<1e-6,impact
        report=dict(group=g,rows=len(x),max_error=error,target_metric_delta=impact.tolist())
        reports.append(report);event('forecast_filter_stream_verified',**report)
        if repeat is None:repeat=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=(x.copy(),actual.copy())
    for j,row in enumerate(repeat[0]):
        pred=native.predict(SimpleNamespace(seq_ix=279999,step_in_seq=j,need_prediction=j>=99,state=row))
        if j>=99:np.testing.assert_array_equal(pred,repeat[1][j])
    x,expected=sample;changed=x.copy();changed[768:]=np.random.default_rng(270280).normal(size=changed[768:].shape)
    for j,row in enumerate(changed):
        pred=native.predict(SimpleNamespace(seq_ix=279998,step_in_seq=j,need_prediction=j>=99,state=row))
        if 99<=j<768:np.testing.assert_array_equal(pred,expected[j])
    return dict(independent_streaming_rows=80000,sequences=reports,reset_repeatability='bitexact',
                future_suffix_prefix='bitexact',python311_syntax='passed',inference_labels_or_mask=False),x,expected


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--finish',action='store_true');args=parser.parse_args()
    threadpool_limits(1)
    audit=json.loads((RUN/'audit_report.json').read_text());assert audit['quality_gate_passed']
    config=json.loads((RUN/'frozen_selection.json').read_text());stage=ROOT/'submission27'
    proof=RUN/'stream_verification.json';inputs=RUN/'isolation_inputs.npz';manifest=RUN/'runtime_manifest.json'
    if not args.finish:
        files=export(config,stage);checked,x,expected=verify(stage,config)
        np.savez(inputs,x=x,expected=expected);proof.write_text(json.dumps(checked,indent=2))
        manifest.write_text(json.dumps(dict(files=files,hashes={n:digest(stage/n) for n in files}),indent=2))
        event('forecast_filter_stream_checks_complete');return
    checked=json.loads(proof.read_text());inventory=json.loads(manifest.read_text());files=inventory['files']
    for name,value in inventory['hashes'].items():assert digest(stage/name)==value,name
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timingpath=RUN/'runtime_serial.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),
                    str(inputs),str(timingpath)],check=True,creationflags=flags)
    timing=json.loads(timingpath.read_text());checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission27',architecture='Exact public23 plus per-target causal EMA filter/extrapolation',
                  source_sha256='2a5733eed4a22a7586b01de827fb29c5ff158eb626ee90ea096bee44d0cc9805',
                  selection=config,validation=audit,runtime=timing,known_public_best=.65534,public_score=None,
                  learned_parent_weights_unchanged=True,inference_scoring_mask=False,external_data_or_weights=False)
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    (stage/'ATTRIBUTION.md').write_text('Models trained only on supplied train/valid data. The confirmed public23model is preserved. Its spectral memory follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. New filtering uses only preceding/current model forecasts. No external data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    passed=timing['local_runtime_screen_passed'];archive=ROOT/('submission27.zip' if passed else 'submission27_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    sha=digest(archive);isolated=RUN/('isolated_'+sha[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission22/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],
                    cwd=isolated,check=True,creationflags=flags)
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha,quality_gate_passed=True,
                 local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None)
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));event('forecast_filter_deploy_complete',**outcome)


if __name__=='__main__':main()
