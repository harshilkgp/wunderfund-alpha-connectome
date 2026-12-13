"""Validate the broad-data candidate and package only its runtime dependencies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from submission22.helpers.bundle import export,load
from submission21.helpers.evaluate import apply,apply14,C14,public14_head
from submission14.helpers.core import Encoder
from submission12.helpers.core import Extractor
from threadpoolctl import threadpool_limits
from utils import DataPoint
import subprocess,zipfile,shutil


def verify(model,config,stage):
    native=load(stage);encoder=Encoder();base_model=Extractor();old=public14_head();reader=Reader('valid')
    rows=np.arange(20000);reports=[];saved=None;sample=None
    def reference(x):
        torch.set_flush_denormal(True)
        f=encoder.extract(x,rows);latent,base9=base_model.extract(x,rows)
        with torch.no_grad():
            xx=torch.from_numpy(f)
            base=apply14(old(xx,torch.from_numpy(base9)).numpy(),base9,C14)
            if config.get('residual_mode'):
                packed=np.column_stack((f,latent[:,:256],base)).astype(np.float32)
                prediction=base+np.asarray(config['blends'],np.float32)*model(torch.from_numpy(packed)).numpy()
            else:prediction=apply(model(xx).numpy(),base,config)
        return f,base,prediction
    for g in (1,2,101,1001):
        x,y,mask=reader.read(g);f,base,expected=reference(x);actual=np.zeros_like(expected);fe=0.
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=native.predict(DataPoint(g,j,j>=99,row))
            fe=max(fe,float(abs(native.parent.hstate[0]-f[j]).max()))
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all()
                actual[j]=p
        np.testing.assert_allclose(actual[99:],expected[99:],atol=3e-4,rtol=2e-4)
        assert fe<3e-4,fe
        delta=score(moments(y[mask],actual[mask]))-score(moments(y[mask],expected[mask]))
        assert abs(delta).max()<1e-5,delta
        report=dict(group=g,rows=20000,max_prediction_error=float(abs(actual[99:]-expected[99:]).max()),
                    max_feature_error=fe,target_metric_delta=delta.tolist())
        reports.append(report);event('broad_head_stream_verified',**report)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=(x.copy(),f.copy(),base.copy(),expected.copy(),actual.copy())
    for j,row in enumerate(saved[0]):
        p=native.predict(DataPoint(212999,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,saved[1][j])
    x,f,base,expected,actual=sample
    changed=x.copy();changed[768:]=np.random.default_rng(210280).normal(size=changed[768:].shape)
    ff,bb,pp=reference(changed)
    np.testing.assert_array_equal(ff[:768,96:],f[:768,96:])
    # The public14 reference also contains FFT spectral memory. Its unchanged
    # prefix may differ by roundoff when the future suffix changes.
    base_prefix_error=float(abs(bb[:768]-base[:768]).max())
    assert base_prefix_error<3e-5,base_prefix_error
    pe=float(abs(pp[:768]-expected[:768]).max());assert pe<3e-5,pe
    torch.set_flush_denormal(False)
    for j,row in enumerate(changed):
        p=native.predict(DataPoint(212998,j,j>=99,row))
        if 99<=j<768:np.testing.assert_array_equal(p,actual[j])
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,
                reset_repeatability='bitexact',native_future_suffix_prefix='bitexact',
                reference_future_suffix_prediction_error=pe,reference_future_suffix_public14_error=base_prefix_error,python311_syntax='passed',
                feature_storage='float16 training cache; full float32 online/reference features'),x,actual


def main():
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    path=RUN/'audit_report.json';report=json.loads(path.read_text()) if path.exists() else None
    if not report or not report['quality_gate_passed']:
        existing=RUN/'final_outcome.json'
        if not existing.exists():existing.write_text(json.dumps(dict(quality_gate_passed=False,reason='Frozen audit gates did not pass; preserve public14',audit=report,public_score=None),indent=2))
        event('broad_head_not_deployed');return
    config=json.loads((RUN/'frozen_selection.json').read_text())
    model=make_net(config['family']);model.load_state_dict(candidates()[config['name']]);model.eval()
    stage=ROOT/'submission22';files=export(model,config,stage)
    checked,x,expected=verify(model,config,stage)
    inputs=RUN/'isolation_inputs.npz';np.savez(inputs,x=x,expected=expected)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timing_path=RUN/'runtime_serial.json'
    event('broad_head_serial_runtime_started')
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),
                    str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text());passed=timing['local_runtime_screen_passed']
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    architecture=('Exact public14 plus an analytic922feature linear correlation-gradient residual' if config['family']=='linear' else
                  'Exact public14 plus one bounded rank16 recurrent-state correlation-gradient residual')
    metadata=dict(candidate='submission22',architecture=architecture,
                  source_public14_sha256='5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414',
                  selection=config,validation=report,runtime=timing,
                  training=json.loads((RUN/'training_complete.json').read_text()),
                  inference='No extra backbone; full causal inputs and reset at each sequence',
                  training_cache='Half-precision storage only; online features remain float32',
                  scoring_mask_is_input=False,external_market_data_or_weights=False,
                  known_public_best=dict(version='submission14',score=.65510),public_score=None,
                  requested_public_score=.67,requested_score_verified=False,
                  runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    (stage/'ATTRIBUTION.md').write_text('Independent broad-data low-rank signed/quadratic readout and streaming runtime. Spectral memory concept: Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Only supplied train/valid data and existing provided/trained weights are used. No external market data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    archive=ROOT/('submission22.zip' if passed else 'submission22_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission22/helpers/verify_isolated.py'),str(isolated),
                    str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,
                 quality_gate_passed=True,local_runtime_screen_passed=passed,
                 standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',
                 public_score=None,requested_score_verified=False)
    if passed:
        # The exact previously scored7/model20 payload has already been backed up.
        assert (ROOT/'submission20_0.65508.zip').exists()
        shutil.copy2(archive,ROOT/'submission7.zip');outcome['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));event('broad_head_deploy_complete',**outcome)


if __name__=='__main__':main()
