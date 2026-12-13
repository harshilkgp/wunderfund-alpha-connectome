"""Independently verify the frozen spectral ensemble, then build the ZIP."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission10.helpers.common import *
from submission10.helpers.bundle import export_stage,load,benchmark
from submission10.helpers.evaluate import apply
from threadpoolctl import threadpool_limits
import zipfile,shutil
from utils import DataPoint


def verify(model,stage,config):
    net=load(stage);forecasters=Forecasters(config['control']);norm=normalizer();reader=Reader('valid')
    records=[];saved=None;sample=None;sample_predictions=None;rows=np.arange(20000)
    for group in (1,2,101,1001):
        torch.set_flush_denormal(True);x,_,_=reader.read(group);f=features(x,norm)
        with torch.no_grad():spectral=model(torch.from_numpy(f[None]),return_states=False)[0].numpy()[0]
        bases,_=forecasters.predict(x,rows);expected=apply(spectral,bases,config,x[:,104:112]);actual=np.zeros_like(expected)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            pred=net.predict(DataPoint(group,j,j>=99,row))
            if j<99:assert pred is None
            else:
                assert pred.shape==(2,) and pred.dtype==np.float32 and np.isfinite(pred).all();actual[j]=pred
        np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-4,rtol=2e-4)
        record=dict(group=group,max_error=float(abs(actual[99:]-expected[99:]).max()));records.append(record)
        print(json.dumps(dict(phase='spectral_stream_verify',**record)),flush=True)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if group==101:sample=x.copy();sample_predictions=actual.copy()
    for j,row in enumerate(saved[0]):
        p=net.predict(DataPoint(99991,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,saved[1][j])
    # FFT/chunk equivalence includes chunks shorter than the update stride.
    torch.set_flush_denormal(True);f=features(sample,norm);xx=torch.from_numpy(f[None]);pieces=[];state=None
    with torch.no_grad():
        full=model(xx,return_states=False)[0].numpy()[0]
        boundaries=[0,1,2,3,333,777,4096,8193,20000]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            piece,state=model(xx[:,a:b],state);pieces.append(piece.numpy()[0])
    chunk_error=float(abs(full-np.concatenate(pieces)).max());assert chunk_error<3e-5,chunk_error
    changed=sample.copy();changed[768:]=np.random.default_rng(100312).normal(size=changed[768:].shape)
    with torch.no_grad():q=model(torch.from_numpy(features(changed,norm)[None]),return_states=False)[0].numpy()[0]
    prefix_error=float(abs(full[:768]-q[:768]).max());assert prefix_error<3e-5,prefix_error
    return dict(independent_torch_streaming_rows=80000,sequences=records,reset_repeatability='passed',
      irregular_chunk_max_error=chunk_error,future_suffix_prefix_max_error=prefix_error,
      python311_syntax='passed',cpu_denormal_flush_disabled=True),sample,sample_predictions


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());path=RUN/'audit_report.json'
    report=json.loads(path.read_text()) if path.exists() else None
    if not report or not report['quality_gate_passed']:
        outcome=dict(quality_gate_passed=False,selected_archive=str(ROOT/'submission7.zip'),
          reason='Spectral candidate did not pass the frozen quality gate; previous best archive preserved',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True);return
    states,model_config=candidates();model=SpectralNet(**model_config);model.load_state_dict(states[config['name']]);model.eval()
    stage=ROOT/'submission10';files=export_stage(model,config,config['control'],stage)
    checked,sample,isolated_expected=verify(model,stage,config);timing=benchmark(dict(selected=stage),sample)
    (RUN/'runtime.json').write_text(json.dumps(timing,indent=2));passed=timing['results']['selected']['local_runtime_screen_passed']
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission10',architecture='Independent multi-rate spectral state-space memory with learned stable oscillators, gated residual layers and current-row feature head',
      trained_from='Random initialization; only provided train/valid labels, no external weights or teachers',
      features='112raw,336causal EMA deviations,112causal local-volatility normalized deviations,8missing flags; original-fit-only fixed statistics',
      temporal_stride=model.stride,training='Two full original-fit passes excluding1061 original holdout groups; adaptation only valid%4==0; global absolute-target-weighted loss',
      selection=config,validation=report,runtime=timing,scoring_mask_is_prediction_input=False,
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False,
      dependencies=['numpy','scipy (Numba BLAS support)','numba','threadpoolctl'])
    if (RUN/'widening.json').exists():metadata['capacity_widening']=json.loads((RUN/'widening.json').read_text())
    if (RUN/'refit_complete.json').exists():metadata['anchored_linear_readout_candidates']=json.loads((RUN/'refit_complete.json').read_text())
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    archive=ROOT/('submission10.zip' if passed else 'submission10_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    # -I excludes cwd/PYTHONPATH and the training-helper script directory.
    # Check predictions AND each local module's origin in a fresh interpreter.
    import subprocess
    input_path=RUN/'isolation_inputs.npz';isolation_report=RUN/'isolation_report.json'
    np.savez(input_path,x=sample,expected=isolated_expected)
    subprocess.run([sys.executable,'-I',str(ROOT/'submission10/helpers/verify_isolated.py'),str(isolated),str(input_path),str(isolation_report)],
      cwd=str(isolated),check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,
      local_runtime_screen_passed=passed,isolated_zip_rows_compared=20000,zip_crc='passed',public_score=None,requested_score_verified=False)
    outcome['standalone_verification']=json.loads(isolation_report.read_text())
    if passed:
        assert (ROOT/'submission7_0.65484.zip').exists();shutil.copy2(archive,ROOT/'submission7.zip');outcome['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
