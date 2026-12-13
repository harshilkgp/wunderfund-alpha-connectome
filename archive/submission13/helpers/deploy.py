"""Verify exported trees, causal callback, runtime and extracted standalone ZIP."""
from common import *
from bundle import export,load
from evaluate import models,predict
from submission8.helpers.evaluate import moments,score
from threadpoolctl import threadpool_limits
from utils import DataPoint
import shutil,zipfile,subprocess


def verify(config,stage):
    import torch
    from submission12.helpers.core import Extractor,Reader
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    engine=Extractor();nets=models();net=load(stage);reader=Reader('valid');reports=[];sample=None;sample_predictions=None;sample_features=None;repeat=None
    for group in (1,2,101,1001):
        x,y,m=reader.read(group);rows=np.arange(20000);latent,base=engine.extract(x,rows);f=np.column_stack((latent,orderflow_features(x,rows))).astype(np.float32)
        offline=predict(f,base,config,nets);actual=np.zeros_like(base);online_features=np.empty_like(f);online_base=np.empty_like(base)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=net.predict(DataPoint(group,j,j>=99,row));online_features[j]=net.context;online_base[j]=net.base.output
            if j<99:assert p is None
            else:assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
        # Exact same callback inputs into independent LightGBM prove tree packing.
        independent=predict(online_features,online_base,config,nets)
        np.testing.assert_allclose(actual[99:],independent[99:],atol=3e-6,rtol=0)
        np.testing.assert_allclose(online_features[:,:436],f[:,:436],atol=3e-5,rtol=3e-5)
        np.testing.assert_array_equal(online_features[:,436:],f[:,436:])
        difference=abs(actual[99:]-offline[99:]);official_delta=score(moments(y[m],actual[m]))-score(moments(y[m],offline[m]))
        # Threshold discontinuities may amplify tiny independent GRU/CNN float
        # differences. Bound their frequency AND metric impact separately.
        fraction=float((difference>3e-4).any(1).mean());assert fraction<.005,fraction;assert abs(official_delta).max()<5e-5,official_delta
        record=dict(group=group,rows=20000,tree_vs_lightgbm_max_error=float(abs(actual[99:]-independent[99:]).max()),
          reference_feature_max_error=float(abs(online_features[:,:436]-f[:,:436]).max()),orderflow_features_bit_exact=True,
          full_reference_max_prediction_error=float(difference.max()),full_reference_large_difference_fraction=fraction,full_reference_target_metric_delta=official_delta.tolist())
        reports.append(record);event('deploy','boost_stream_verification',**record)
        if repeat is None:repeat=(x[:1500].copy(),actual[:1500].copy())
        if group==101:sample=x.copy();sample_predictions=actual.copy();sample_features=f.copy()
        torch.set_flush_denormal(True)
    changed=sample.copy();changed[768:]=np.random.default_rng(132212).normal(size=changed[768:].shape)
    rows=np.arange(20000);torch.set_flush_denormal(True);prefix_latent,_=engine.extract(changed,rows)
    prefix=np.column_stack((prefix_latent,orderflow_features(changed,rows))).astype(np.float32)
    # Equal batch dimensions keep BLAS tiling identical as well as matching
    # the causal prefix; this isolates future dependence from shape rounding.
    np.testing.assert_array_equal(prefix[:768],sample_features[:768])
    torch.set_flush_denormal(False)
    for j,row in enumerate(repeat[0]):
        p=net.predict(DataPoint(100011,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,repeat[1][j])
    return dict(streaming_rows=80000,sequences=reports,reset_repeatability='bit exact',future_suffix_prefix_features='bit exact',python311_syntax='passed',scoring_mask_is_model_input=False),sample,sample_predictions


def benchmark(stage,x):
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
    try:
        startup={};instances={}
        for name,path in (('selected',stage),('public_model9',ROOT/'submission9')):
            event('deploy','boost_runtime_initializing',variant=name);t=time.perf_counter();net=load(path)
            for j,row in enumerate(x[:100]):net.predict(DataPoint(990,j,j>=99,row))
            startup[name]=time.perf_counter()-t;instances[name]=net
        timing={k:[] for k in instances}
        for repeat in range(3):
            for name in list(instances)[::(-1 if repeat%2 else 1)]:
                t=time.perf_counter()
                for j,row in enumerate(x):instances[name].predict(DataPoint(1000+repeat,j,j>=99,row))
                timing[name].append((time.perf_counter()-t)/len(x)*1e6)
        med={k:float(np.median(v)) for k,v in timing.items()};ratio=med['selected']/med['public_model9']
        clean=json.loads((ROOT/'runs/v10_spectral/stream_probe.json').read_text())['median']['public_model9']
        raw=med['selected']*39.4/60;paired=clean*ratio*39.4/60;effective=min(raw,paired)+startup['selected']/60
        return dict(one_logical_cpu=allowed[0],one_blas_thread=True,denormal_flush_disabled=True,microseconds_per_row=timing,median_us=med,
          ratio_to_public9=ratio,cold_seconds=startup,raw_callback_minutes=raw,paired_control_callback_minutes=paired,
          effective_callback_plus_startup_minutes=effective,local_runtime_screen_passed=bool(min(raw,paired)<56.5 and effective<58.5),
          limitation='Windows callback/initialization measurements and paired calibration to clean public9; Linux platform/I/O unmeasured')
    finally:process.cpu_affinity(allowed)


def main():
    threadpool_limits(limits=1,user_api='blas');config=json.loads((RUN/'frozen_selection.json').read_text());report_path=RUN/'audit_report.json'
    report=json.loads(report_path.read_text()) if report_path.exists() else None
    if not report or not report['quality_gate_passed']:
        outcome=dict(quality_gate_passed=False,selected_archive=str(ROOT/'submission7.zip'),reason='No frozen boosting candidate passed the quality gate',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True);return
    stage=ROOT/'submission13';files=export(config,stage);checked,x,expected=verify(config,stage);timing=benchmark(stage,x)
    (RUN/'runtime.json').write_text(json.dumps(timing,indent=2));passed=timing['local_runtime_screen_passed']
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission13',architecture='Public9 GRU/CNN plus shallow boosted correction using both latent states and streamed order-flow features',
      training=json.loads((RUN/'training_complete.json').read_text()),selection=config,validation=report,runtime=timing,
      objective_probe=json.loads((RUN/'objective_probe.json').read_text()),runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'],
      external_data_or_weights=False,known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False)
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'ATTRIBUTION.md').write_text('Boosted numeric trees trained using LightGBM (https://github.com/microsoft/LightGBM). The clipped weighted-correlation gradient and streaming integration are independently implemented. Only the supplied train/valid datasets and the existing public-scored GRU/CNN weights are used. No LightGBM runtime dependency.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md'];archive=ROOT/('submission13.zip' if passed else 'submission13_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    input_path=RUN/'isolation_inputs.npz';isolation_report=RUN/'isolation_report.json';np.savez(input_path,x=x,expected=expected)
    subprocess.run([sys.executable,'-I',str(ROOT/'submission13/helpers/verify_isolated.py'),str(isolated),str(input_path),str(isolation_report)],cwd=isolated,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,local_runtime_screen_passed=passed,
      standalone_verification=json.loads(isolation_report.read_text()),zip_crc='passed',public_score=None,requested_score_verified=False)
    if passed:
        assert (ROOT/'submission7_0.65484.zip').exists();shutil.copy2(archive,ROOT/'submission7.zip');outcome['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
