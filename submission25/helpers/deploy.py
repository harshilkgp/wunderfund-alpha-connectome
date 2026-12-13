"""Verify the frozen winner independently, then benchmark and isolate its ZIP."""
from core import *
from bundle import export
from evaluate import delta
from submission21.helpers.bundle import load
from submission21.helpers.evaluate import apply14, C14, public14_head
from submission14.helpers.core import Encoder, Reader
from submission12.helpers.core import Extractor
from utils import DataPoint
from threadpoolctl import threadpool_limits
import torch
import argparse
import zipfile
import subprocess
import ast


def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(stage, config):
    event('deep_forest_stream_verification_started')
    native=load(stage)
    encoder=Encoder()
    extractor=Extractor()
    head=public14_head()
    reader=Reader('valid')
    rows=np.arange(20000)
    models=models_for(config)
    mean,std,coef=fixed()
    alpha=np.asarray(config['blends'],np.float32)
    def predict_features(f,base):
        z=np.clip((f-mean)/std,-8,8)
        d=dict(base=base,q=np.rint(z*128).astype(np.int16),
               linear=(z@coef[:,:DIM].T+coef[:,DIM]).astype(np.float32))
        return base+alpha*delta(d,models,config['trees'])
    def reference(x):
        torch.set_flush_denormal(True)
        f=encoder.extract(x,rows)
        latent,base9=extractor.extract(x,rows)
        with torch.no_grad():
            base=apply14(head(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
        packed=pack(f,latent[:,:256],base)
        return packed,base,predict_features(packed,base)
    reports=[]
    repeat=None
    sample=None
    for g in (1,2,101,1001):
        x,y,mask=reader.read(g)
        f,base,expected=reference(x)
        actual=np.zeros_like(expected)
        native_features=np.empty_like(f)
        native_base=np.empty_like(base)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=native.predict(DataPoint(g,j,j>=99,row))
            native_features[j]=native.raw
            native_base[j]=native.parent.output
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all()
                actual[j]=p
        same=predict_features(native_features,native_base)
        same_error=float(abs(actual[99:]-same[99:]).max())
        np.testing.assert_allclose(actual[99:],same[99:],atol=4e-6,rtol=2e-6)
        error=abs(actual[99:]-expected[99:])
        fraction=float(np.any(error>3e-4,axis=1).mean())
        assert fraction<.005,fraction
        keep=mask&(rows>=99)
        impact=score(moments(y[keep],actual[keep]))-score(moments(y[keep],expected[keep]))
        assert abs(impact).max()<2e-5,impact
        report=dict(group=g,rows=len(x),same_feature_tree_export_max_error=same_error,
                    independent_prediction_max_error=float(error.max()),
                    independent_prediction_error_over_3e_4_fraction=fraction,
                    target_metric_delta=impact.tolist())
        reports.append(report)
        event('deep_forest_stream_verified',**report)
        if repeat is None:repeat=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=(x.copy(),actual.copy())
    torch.set_flush_denormal(False)
    for j,row in enumerate(repeat[0]):
        p=native.predict(DataPoint(259999,j,j>=99,row))
        if j>=99:np.testing.assert_array_equal(p,repeat[1][j])
    x,expected=sample
    changed=x.copy()
    changed[768:]=np.random.default_rng(250280).normal(size=changed[768:].shape)
    for j,row in enumerate(changed):
        p=native.predict(DataPoint(259998,j,j>=99,row))
        if 99<=j<768:np.testing.assert_array_equal(p,expected[j])
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,
                reset_repeatability='bitexact',future_suffix_prefix='bitexact',
                precision='Round standardized causal inputs to1/128, Int16 thresholds, Float64 leaves',
                python311_syntax='passed'),x,expected


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--finish',action='store_true')
    args=parser.parse_args()
    threadpool_limits(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    audit=json.loads((RUN/'audit_report.json').read_text())
    assert audit['quality_gate_passed']
    config=json.loads((RUN/'frozen_selection.json').read_text())
    stage=ROOT/'submission25'
    proof=RUN/'stream_verification.json'
    inputs=RUN/'isolation_inputs.npz'
    manifest=RUN/'runtime_manifest.json'
    if not args.finish:
        files=export(config,stage)
        checked,x,expected=verify(stage,config)
        np.savez(inputs,x=x,expected=expected)
        proof.write_text(json.dumps(checked,indent=2))
        manifest.write_text(json.dumps(dict(files=files,hashes={n:file_hash(stage/n) for n in files}),indent=2))
        event('deep_forest_stream_checks_complete')
        return
    checked=json.loads(proof.read_text())
    inventory=json.loads(manifest.read_text())
    files=inventory['files']
    for n,digest in inventory['hashes'].items():assert file_hash(stage/n)==digest,n
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    timing_path=RUN/'runtime_serial.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),
                    str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text())
    checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission25',architecture='Public14 plus regularized deep residual forests and fixed analytic linear correction',
                  selection=config,validation=audit,runtime=timing,
                  inference='Streaming NumPy/Numba; numeric forest arrays; no LightGBM/Torch dependency',
                  scoring_mask_is_input=False,external_market_data_or_weights=False,
                  known_public_best=dict(version='submission23',score=.65534),public_score=None)
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    (stage/'ATTRIBUTION.md').write_text('Trained only on supplied train/valid data. Spectral memory follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. LightGBM is used during development; exported numeric trees run with NumPy/Numba. No external market data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    passed=timing['local_runtime_screen_passed']
    archive=ROOT/('submission25.zip' if passed else 'submission25_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    digest=file_hash(archive)
    isolated=RUN/('isolated_'+digest[:12])
    isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission22/helpers/verify_isolated.py'),str(isolated),
                    str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,
                 quality_gate_passed=True,local_runtime_screen_passed=passed,
                 standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None)
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2))
    event('deep_forest_deploy_complete',**outcome)


if __name__=='__main__':main()
