"""Independently check the frozen model, then package and preserve public14."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission16.helpers.core import *
from submission16.helpers.bundle import export,load
from submission16.helpers.evaluate import apply
from utils import DataPoint
from threadpoolctl import threadpool_limits
import zipfile,subprocess,shutil


def verify(head,config,stage):
    net=load(stage);frozen=Frozen();reader=Reader('valid');rows=np.arange(20000);reports=[];saved=None;sample=None
    for group in (1,2,101,1001):
        torch.set_flush_denormal(True);x,y,mask=reader.read(group);features,experts,base=frozen.extract(x,rows)
        with torch.no_grad():raw=head(torch.from_numpy(features),torch.from_numpy(experts),torch.from_numpy(base)).numpy()
        expected=apply(raw,base,config);actual=np.zeros_like(expected)
        normalized=np.clip(features,head.mean.numpy()-8*head.std.numpy(),head.mean.numpy()+8*head.std.numpy());feature_error=0.;parent_error=0.
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=net.predict(DataPoint(group,j,j>=99,row));feature_error=max(feature_error,float(abs(net.state[0]-normalized[j]).max()));parent_error=max(parent_error,float(abs(net.parent.output-base[j]).max()))
            if j<99:assert p is None
            else:assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
        np.testing.assert_allclose(actual[99:],expected[99:],atol=3e-4,rtol=2e-4)
        assert feature_error<1e-3,feature_error;assert parent_error<3e-5,parent_error
        delta=score(moments(y[mask],actual[mask]))-score(moments(y[mask],expected[mask]));assert abs(delta).max()<1e-5,delta
        report=dict(group=group,rows=20000,max_prediction_error=float(abs(actual[99:]-expected[99:]).max()),clipped_feature_error=feature_error,parent15_error=parent_error,target_metric_delta=delta.tolist());reports.append(report);event('conditional_stream_verify',**report)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if group==101:sample=(x.copy(),features.copy(),base.copy(),expected.copy(),actual.copy())
    torch.set_flush_denormal(False)
    for j,row in enumerate(saved[0]):
        p=net.predict(DataPoint(162999,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,saved[1][j])
    x,original_features,original_base,original_predictions,actual=sample
    changed=x.copy();changed[768:]=np.random.default_rng(162280).normal(size=changed[768:].shape);torch.set_flush_denormal(True)
    f,e,b=frozen.extract(changed,rows)
    np.testing.assert_array_equal(f[:768,:304],original_features[:768,:304]);np.testing.assert_array_equal(f[:768,400:432],original_features[:768,400:432])
    base_prefix_error=float(abs(b[:768]-original_base[:768]).max());assert base_prefix_error<3e-5
    with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(e),torch.from_numpy(b)).numpy()
    p=apply(raw,b,config);prefix_error=float(abs(p[:768]-original_predictions[:768]).max());assert prefix_error<3e-5
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,reset_repeatability='bitexact',future_suffix_gru_cnn_and_current_latents='bitexact',
                future_suffix_parent_prediction_error=base_prefix_error,future_suffix_prediction_error=prefix_error,python311_syntax='passed',denormal_flush_disabled=True),x,actual


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());path=RUN/'audit_report.json';report=json.loads(path.read_text()) if path.exists() else None
    if not report or not report['quality_gate_passed']:
        result=dict(quality_gate_passed=False,selected_archive=str(ROOT/'submission7.zip'),reason='Conditional model did not pass frozen selection/audit quality checks; retain15 and public14',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('conditional_not_selected',**result);return
    head=ConditionalHead();head.load_state_dict(candidates()[config['name']]);head.eval();stage=ROOT/'submission16';files=export(head,config,stage)
    checked,x,expected=verify(head,config,stage);inputs=RUN/'isolation_inputs.npz';np.savez(inputs,x=x,expected=expected)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timing_path=RUN/'runtime_serial.json'
    event('conditional_serial_runtime_started')
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text());passed=timing['local_runtime_screen_passed'];checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission16',architecture='Frozen single-GRU/CNN/spectral model15 plus a compact conditional expert decoder; all components causal',
                  selection=config,validation=report,runtime=timing,training=json.loads((RUN/'training_complete.json').read_text()),plan=json.loads((RUN/'plan.json').read_text()),
                  metric_gradient_check=json.loads((RUN/'metric_gradient_check.json').read_text()),known_public_best=dict(version='submission14',score=.65510),
                  public_score=None,requested_public_score=.67,requested_score_verified=False,scoring_mask_is_input=False,external_market_data_or_weights=False,
                  runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'ATTRIBUTION.md').write_text('Independent causal spectral memory inspired by Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. All GRU/CNN training, conditional expert decoder, global-correlation surrogate and runtime integration independently implemented using supplied train/valid data only. No external data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md'];archive=ROOT/('submission16.zip' if passed else 'submission16_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None,requested_score_verified=False)
    if passed:
        assert (ROOT/'submission14_0.65510.zip').exists() and (ROOT/'submission15.zip').exists()
        alias_tmp=ROOT/'submission7.tmp.zip';shutil.copy2(archive,alias_tmp)
        assert hashlib.sha256(alias_tmp.read_bytes()).hexdigest()==digest
        os.replace(alias_tmp,ROOT/'submission7.zip');result['selected_archive']=str(ROOT/'submission7.zip')
        p=ROOT/'runs/public_results.json';d=json.loads(p.read_text());d['current_submission7_zip']=dict(version='submission16',sha256=digest,public_score=None,local_audit=report['official']['weighted_pearson'],local_every20=report['every20']['weighted_pearson'],known_public_baseline=.65510,known_public_baseline_archive='submission14_0.65510.zip',requested_public_score_verified=False)
        d.setdefault('unscored_candidates',{})['submission16']=dict(archive=archive.name,selected_alias='submission7.zip',sha256=digest,public_score=None,local_audit=report['official']['weighted_pearson'],quality_gate_passed=True,local_runtime_screen_passed=True)
        d['archive_note']='Public14 scored0.65510 and is preserved. submission7.zip now contains unscored conditional16; model15 retained separately. Public0.67 unverified.'
        tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
    (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('conditional_deploy_complete',**result)


if __name__=='__main__':main()
