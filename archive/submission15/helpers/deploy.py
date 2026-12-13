"""Verify and package the combined model after its frozen audit passes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission15.helpers.core import *
from submission15.helpers.bundle import export,load
from utils import DataPoint
from threadpoolctl import threadpool_limits
import zipfile,shutil,subprocess


def verify(head,config,stage):
    net=load(stage);encoder=Encoder();forecasters=Forecasters(config);reader=Reader('valid');reports=[];saved=None;sample=None;sample_actual=None;sample_f=None;sample_prior=None;sample_public=None;sample_expected=None;rows=np.arange(20000)
    for group in (1,2,101,1001):
        torch.set_flush_denormal(True);x,y,mask=reader.read(group);f=encoder.extract(x,rows);prior,public=forecasters.predict(x,rows)
        with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(public)).numpy()
        expected=apply(raw,public,prior,config);actual=np.zeros_like(expected);feature_error=0.;prior_error=0.;torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=net.predict(DataPoint(group,j,j>=99,row));feature_error=max(feature_error,float(abs(net.hstate[0]-f[j]).max()));prior_error=max(prior_error,float(abs(net.base.output-prior[j]).max()))
            if j<99:assert p is None
            else:assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
        np.testing.assert_allclose(actual[99:],expected[99:],atol=3e-4,rtol=2e-4);assert feature_error<3e-4,feature_error;assert prior_error<3e-5,prior_error
        delta=score(moments(y[mask],actual[mask]))-score(moments(y[mask],expected[mask]));assert abs(delta).max()<1e-5,delta
        report=dict(group=group,rows=20000,max_prediction_error=float(abs(actual[99:]-expected[99:]).max()),max_feature_error=feature_error,joint_prior_error=prior_error,target_metric_delta=delta.tolist());reports.append(report);event('combined_stream_verify',**report)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if group==101:sample=x.copy();sample_actual=actual.copy();sample_f=f.copy();sample_prior=prior.copy();sample_public=public.copy();sample_expected=expected.copy()
    torch.set_flush_denormal(False)
    for j,row in enumerate(saved[0]):
        p=net.predict(DataPoint(152999,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,saved[1][j])
    changed=sample.copy();changed[768:]=np.random.default_rng(152280).normal(size=changed[768:].shape);torch.set_flush_denormal(True);f=encoder.extract(changed,rows);prior,public=forecasters.predict(changed,rows)
    np.testing.assert_array_equal(f[:768,96:],sample_f[:768,96:]);np.testing.assert_array_equal(prior[:768],sample_prior[:768]);np.testing.assert_array_equal(public[:768],sample_public[:768])
    prefix_error=float(abs(f[:768,:96]-sample_f[:768,:96]).max());assert prefix_error<3e-4,prefix_error
    with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(public)).numpy()
    pp=apply(raw,public,prior,config);prediction_prefix_error=float(abs(pp[:768]-sample_expected[:768]).max());assert prediction_prefix_error<3e-5,prediction_prefix_error
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,reset_repeatability='bitexact',future_suffix_current_features='bitexact',
      future_suffix_joint_prior='bitexact',future_suffix_public9_reference='bitexact',future_suffix_memory_feature_error=prefix_error,
      future_suffix_prediction_error=prediction_prefix_error,python311_syntax='passed',cpu_denormal_flush_disabled=True),sample,sample_actual


def benchmark(stage,x):
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
    try:
        startup={};instances={}
        for name,path in (('selected',stage),('public_model9',ROOT/'submission9')):
            event('combined_runtime_initializing',variant=name);t=time.perf_counter();net=load(path)
            for j,row in enumerate(x[:100]):net.predict(DataPoint(990,j,j>=99,row))
            startup[name]=time.perf_counter()-t;instances[name]=net
        timing={k:[] for k in instances}
        for repeat in range(3):
            for name in list(instances)[::(-1 if repeat%2 else 1)]:
                torch.set_flush_denormal(False);t=time.perf_counter()
                for j,row in enumerate(x):instances[name].predict(DataPoint(1000+repeat,j,j>=99,row))
                timing[name].append((time.perf_counter()-t)/len(x)*1e6)
        med={k:float(np.median(v)) for k,v in timing.items()};ratio=med['selected']/med['public_model9'];clean=json.loads((ROOT/'runs/v10_spectral/stream_probe.json').read_text())['median']['public_model9']
        raw=med['selected']*39.4/60;paired=clean*ratio*39.4/60;effective=min(raw,paired)+startup['selected']/60
        return dict(one_logical_cpu=allowed[0],one_blas_thread=True,denormal_flush_disabled=True,microseconds_per_row=timing,median_us=med,ratio_to_public9=ratio,
          cold_seconds=startup,raw_callback_minutes=raw,paired_control_callback_minutes=paired,effective_callback_plus_startup_minutes=effective,
          local_runtime_screen_passed=bool(min(raw,paired)<56.5 and effective<58.5),
          limitation='Raw Windows callbacks/startup and paired calibration to clean public9; actual Linux platform andI/O not measured')
    finally:process.cpu_affinity(allowed)


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());p=RUN/'audit_report.json';report=json.loads(p.read_text()) if p.exists() else None
    if not report or not report['quality_gate_passed']:
        result=dict(quality_gate_passed=False,selected_archive=str(ROOT/'submission7.zip'),reason='Frozen combined model did not beat all comparison controls under quality checks',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);return
    head=Head();head.load_state_dict(head_candidates()[config['head_state']]);head.eval();stage=ROOT/'submission15';files=export(head,config,stage)
    checked,x,expected=verify(head,config,stage);timing=benchmark(stage,x);(RUN/'runtime.json').write_text(json.dumps(timing,indent=2));passed=timing['local_runtime_screen_passed']
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission15',architecture='Single jointly fine-tuned GRU/CNN prior plus independent spectral memory and every-event nonlinear current-feature correction',
      inference='Only one GRU pair; the fast correction does not depend on the public9 GRU states, so no duplicate expensive inference is needed',
      selection=config,validation=report,runtime=timing,fast_head_training=json.loads((ROOT/'runs/v14_fast_head/training_complete.json').read_text()),
      fast_head_plan=json.loads((ROOT/'runs/v14_fast_head/plan.json').read_text()),joint_training=json.loads((ROOT/'runs/v11_joint/frozen_selection.json').read_text()),
      scoring_mask_is_input=False,external_market_data_or_weights=False,runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'],
      runtime_optimization=dict(unused_spectral_scalar_readout_omitted=True,spectral_recurrence_math_flags=['contract','reassoc'],fixed_modes=8,independent_streaming_rows=80000),
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False)
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'ATTRIBUTION.md').write_text('Independent diagonal spectral memory inspired by Gu etal., On the Parameterization and Initialization of Diagonal State Space Models, NeurIPS2022, https://arxiv.org/abs/2206.11893. Joint GRU training, fast current/memory interaction head and runtime integration are independently implemented. Only supplied train/valid data and provided/trained weights are used.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md'];archive=ROOT/('submission15.zip' if passed else 'submission15_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    inputs=RUN/'isolation_inputs.npz';isolation_report=RUN/'isolation_report.json';np.savez(inputs,x=x,expected=expected)
    subprocess.run([sys.executable,'-I',str(ROOT/'submission15/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation_report)],cwd=isolated,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,local_runtime_screen_passed=passed,
      standalone_verification=json.loads(isolation_report.read_text()),zip_crc='passed',public_score=None,requested_score_verified=False)
    if passed:
        assert (ROOT/'submission7_0.65484.zip').exists();shutil.copy2(archive,ROOT/'submission7.zip');result['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
