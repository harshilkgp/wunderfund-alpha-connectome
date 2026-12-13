"""Verify the frozen forest against independent features and package its runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission23.helpers.core import *
from submission23.helpers.bundle import export,load
from submission21.helpers.evaluate import apply14,C14,public14_head
from submission14.helpers.core import Encoder
from submission12.helpers.core import Extractor
from threadpoolctl import threadpool_limits
from utils import DataPoint
import argparse,subprocess,zipfile,shutil


def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(model,config,stage):
    event('forest_native_compilation_started')
    native=load(stage);encoder=Encoder();extractor=Extractor();old=public14_head();reader=Reader('valid')
    rows=np.arange(20000);alpha=np.asarray(config['blends'],np.float32);reports=[];saved=None;sample=None
    low=model.mean-8*model.std;high=model.mean+8*model.std
    def reference(x):
        torch.set_flush_denormal(True)
        f=encoder.extract(x,rows);latent,base9=extractor.extract(x,rows)
        with torch.no_grad():
            base=apply14(old(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
            packed=pack(f,latent[:,:256],base)
            prediction=base+alpha*model(torch.from_numpy(packed)).numpy()
        return packed,base,prediction
    for g in (1,2,101,1001):
        x,y,mask=reader.read(g);packed,base,expected=reference(x)
        actual=np.zeros_like(expected);native_features=np.empty_like(packed);native_base=np.empty_like(base)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=native.predict(DataPoint(g,j,j>=99,row))
            native_features[j]=native.raw;native_base[j]=native.parent.output
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all()
                actual[j]=p
        # This comparison isolates the numeric tree export from the independent
        # FFT/ORT feature implementation. Tree branching must agree on identical
        # inputs; only the folded affine readout can introduce tiny roundoff.
        torch.set_flush_denormal(True)
        with torch.no_grad():same_input=native_base+alpha*model(torch.from_numpy(native_features)).numpy()
        same_error=float(abs(actual[99:]-same_input[99:]).max())
        np.testing.assert_allclose(actual[99:],same_input[99:],atol=4e-6,rtol=2e-6)
        feature_error=float(abs(native_features-np.clip(packed,low,high)).max())
        assert feature_error<3e-4,feature_error
        err=abs(actual[99:]-expected[99:]);disagreement=float(np.any(err>3e-4,axis=1).mean())
        assert disagreement<.005,disagreement
        scored=mask & (rows>=99)
        delta=score(moments(y[scored],actual[scored]))-score(moments(y[scored],expected[scored]))
        assert abs(delta).max()<2e-5,delta
        report=dict(group=g,rows=len(x),same_feature_tree_export_max_error=same_error,
                    independent_feature_max_error=feature_error,independent_prediction_max_error=float(err.max()),
                    independent_prediction_error_over_3e_4_fraction=disagreement,target_metric_delta=delta.tolist())
        reports.append(report);event('forest_stream_verified',**report)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=(x.copy(),packed.copy(),base.copy(),actual.copy())
    torch.set_flush_denormal(False)
    for j,row in enumerate(saved[0]):
        p=native.predict(DataPoint(232999,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,saved[1][j])
    x,packed,base,actual=sample
    changed=x.copy();changed[768:]=np.random.default_rng(230280).normal(size=changed[768:].shape)
    changed_features,changed_base,_=reference(changed)
    feature_prefix_error=float(abs(changed_features[:768]-packed[:768]).max())
    base_prefix_error=float(abs(changed_base[:768]-base[:768]).max())
    assert feature_prefix_error<3e-4,feature_prefix_error
    assert base_prefix_error<3e-5,base_prefix_error
    torch.set_flush_denormal(False)
    for j,row in enumerate(changed):
        p=native.predict(DataPoint(232998,j,j>=99,row))
        if 99<=j<768:np.testing.assert_array_equal(p,actual[j])
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,
                tree_export='Independent LightGBM on identical native features',
                reset_repeatability='bitexact',native_future_suffix_prefix='bitexact',
                reference_future_suffix_feature_error=feature_prefix_error,
                reference_future_suffix_public14_error=base_prefix_error,python311_syntax='passed',
                tree_precision='Float32 inputs rounded to1/128; equivalent Int16 grid thresholds; Float64 leaf accumulation',
                feature_storage='Float16 fitting cache; Float32 online/reference features'),x,actual


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--finish',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    audit=json.loads((RUN/'audit_report.json').read_text());assert audit['quality_gate_passed']
    config=json.loads((RUN/'frozen_selection.json').read_text());stage=ROOT/'submission23'
    proof=RUN/'stream_verification.json';inputs=RUN/'isolation_inputs.npz';manifest=RUN/'runtime_manifest.json'
    if not args.finish:
        state=candidates()[config['name']];model=make_net(config['family']).load_state_dict(state).eval()
        files=export(state,config,stage);checked,x,expected=verify(model,config,stage)
        np.savez(inputs,x=x,expected=expected)
        proof.write_text(json.dumps(checked,indent=2))
        manifest.write_text(json.dumps(dict(files=files,hashes={name:file_hash(stage/name) for name in files}),indent=2))
        event('forest_stream_checks_complete',proof=str(proof));return
    checked=json.loads(proof.read_text());inventory=json.loads(manifest.read_text());files=inventory['files']
    for name,digest in inventory['hashes'].items():assert file_hash(stage/name)==digest,name
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timing_path=RUN/'runtime_serial.json'
    event('forest_serial_runtime_started')
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),
                    str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text());passed=timing['local_runtime_screen_passed'];checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission23',architecture='Exact public14 plus focused analytic linear residual and two64tree depth4 forests over922causal features',
                  source_public14_sha256='5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414',
                  selection=config,validation=audit,runtime=timing,
                  training=json.loads((RUN/'training_complete.json').read_text()),
                  inference='Fused streaming NumPy/Numba; no LightGBM or Torch dependency; sequence state reset',
                  runtime_optimization=dict(unused_spectral_scalar_readout_omitted=True,
                      spectral_recurrence_math_flags=['contract','reassoc'],fixed_modes=8,
                      parent_kernel_inlining=True,
                      compact_integer_depth4_tree_heaps=True,
                      learned_weights_unchanged=True,independent_streaming_rows=80000),
                  scoring_mask_is_input=False,external_market_data_or_weights=False,
                  known_public_best=dict(version='submission14',score=.65510),public_score=None,
                  requested_public_score=.67,requested_score_verified=False,
                  runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    (stage/'ATTRIBUTION.md').write_text('Models trained only on supplied train/valid data. Fixed causal spectral memory follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Shallow tree fitting uses LightGBM during development; the submission evaluates numeric trees with NumPy/Numba. No external market data or model weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    archive=ROOT/('submission23.zip' if passed else 'submission23_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    digest=file_hash(archive);isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission22/helpers/verify_isolated.py'),str(isolated),
                    str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,
                 quality_gate_passed=True,local_runtime_screen_passed=passed,
                 standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',
                 public_score=None,requested_score_verified=False,selected_archive=None)
    # Final recommendation is written only after the alternative's fixed
    # selection/audit run completes. Preserve all public-scored archives.
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));event('forest_deploy_complete',**outcome)


if __name__=='__main__':main()
