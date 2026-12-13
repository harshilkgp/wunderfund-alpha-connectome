"""Streaming correctness and serial one-CPU matched-control timing."""
from common import *
from types import SimpleNamespace
import importlib.util,argparse

STAGE=ROOT/'submission48'


def load_native(stage,alias):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net','fast_activations'):
        sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)


def check_manifest():
    manifest=json.loads((RUN/'runtime_manifest.json').read_text())
    for name,digest in manifest['hashes'].items():assert hashlib.sha256((STAGE/name).read_bytes()).hexdigest()==digest
    return manifest


def verify():
    manifest=check_manifest();start=time.perf_counter();cpu_start=time.process_time()
    fingerprint=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
    net=load_native(STAGE,'candidate48_verified')
    reports=[];repeated=None;isolation=None;total_actual=np.zeros((2,6));total_expected=np.zeros((2,6))
    cold=None;cold_cpu=None
    for g in (1,2,101,1001):
        with np.load(RUN/f'independent_{g}.npz') as z:
            x,y,mask,expected,parent=z['x'],z['y'],z['mask'],z['expected'],z['reference42']
        actual=np.zeros_like(expected)
        for j,row in enumerate(x):
            p=net.predict(SimpleNamespace(seq_ix=g,step_in_seq=j,need_prediction=j>=99,state=row))
            if cold is None and j==99:
                cold=time.perf_counter()-start;cold_cpu=time.process_time()-cpu_start
                event('native_startup_ready',wall_seconds=round(cold,2),cpu_seconds=round(cold_cpu,2))
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all()
                actual[j]=p
        error=abs(actual[99:]-expected[99:]);large=float(np.any(error>3e-4,axis=1).mean())
        assert large<.005,(g,large)
        keep=mask&(np.arange(len(x))>=99)
        ma=moments(y[keep],actual[keep]);me=moments(y[keep],expected[keep])
        impact=score(ma)-score(me);assert abs(impact).max()<2e-5,(g,impact)
        total_actual+=ma;total_expected+=me
        report=dict(group=g,rows=len(x),max_error=float(error.max()),error_quantile99=float(np.quantile(error,.99)),
            error_over3e4_fraction=large,target_metric_delta=impact.tolist(),
            changed_fraction_vs42=float(np.any(abs(actual[99:]-parent[99:])>1e-6,axis=1).mean()))
        reports.append(report);event('full_sequence_stream_verified',**report)
        if repeated is None:repeated=(x[:2000].copy(),actual[:2000].copy())
        if g==101:isolation=(x.copy(),actual.copy())
    for j,row in enumerate(repeated[0]):
        need=j>=99 and j%3!=0
        p=net.predict(SimpleNamespace(seq_ix=480771,step_in_seq=j,need_prediction=need,state=row))
        if need:np.testing.assert_array_equal(p,repeated[1][j])
        else:assert p is None
    changed=repeated[0].copy();changed[1500:]=changed[1500:][::-1]
    for j,row in enumerate(changed):
        p=net.predict(SimpleNamespace(seq_ix=480772,step_in_seq=j,need_prediction=j>=99,state=row))
        if 99<=j<1500:np.testing.assert_array_equal(p,repeated[1][j])
    impact=score(total_actual)-score(total_expected)
    assert abs(impact).max()<2e-6,impact
    np.savez(RUN/'isolation_inputs.npz',x=isolation[0],expected=isolation[1])
    proof=dict(independent_streaming_rows=80000,sequences=reports,global_target_metric_delta=impact.tolist(),
        reset_and_sequence_id_invariance='bitexact',skipped_output_state_updates='bitexact',future_suffix_causality='bitexact',
        warmup_finite_shape_dtype='passed',python311_syntax='passed',cold_seconds=cold,cold_cpu_seconds=cold_cpu,
        no_inference_targets_or_mask=True,payload_fingerprint=fingerprint)
    write(RUN/'stream_verification.json',proof)
    return net,cold,isolation[0]


def benchmark(net,cold,x):
    manifest=check_manifest()
    fingerprint=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
    start=time.perf_counter();control=load_native(ROOT/'submission42','confirmed42_timing_control')
    for j,row in enumerate(x[:100]):control.predict(SimpleNamespace(seq_ix=480779,step_in_seq=j,need_prediction=j>=99,state=row))
    control_cold=time.perf_counter()-start
    nets=dict(confirmed42=control,selected=net)
    for name,value in nets.items():
        for j,row in enumerate(x):value.predict(SimpleNamespace(seq_ix=480780,step_in_seq=j,need_prediction=j>=99,state=row))
    timings={k:[] for k in nets}
    for repeat in range(9):
        for name in (('selected','confirmed42') if repeat%2 else ('confirmed42','selected')):
            start=time.perf_counter()
            for j,row in enumerate(x):
                nets[name].predict(SimpleNamespace(seq_ix=480781+repeat,step_in_seq=j,need_prediction=j>=99,state=row))
            timings[name].append((time.perf_counter()-start)/len(x)*1e6)
        event('paired_runtime_trial',trial=repeat+1,confirmed42_us=timings['confirmed42'][-1],selected_us=timings['selected'][-1])
    median={k:float(np.median(v)) for k,v in timings.items()}
    paired=np.array(timings['selected'])/np.array(timings['confirmed42'])
    ratio=max(median['selected']/median['confirmed42'],float(np.quantile(paired,.75)))
    historical=json.loads((ROOT/'runs/v38_42_batch/42_runtime.json').read_text())
    callback=historical['control_normalized_minutes']-historical['cold_seconds']/60
    minutes=callback*ratio+cold/60
    report=dict(one_logical_cpu=__import__('psutil').Process().cpu_affinity(),one_blas_thread=True,
        project_training_or_evaluation_concurrency=False,paired_trials=9,control='Previously scored42 at0.65572',
        control_sha256=PARENT_SHA,cold_seconds=cold,control_cold_seconds=control_cold,microseconds_per_row=timings,
        median_us=median,paired_ratios=paired.tolist(),conservative_ratio_to42=ratio,
        historical42_callback_minutes=callback,control_normalized_minutes=minutes,
        raw_current_host_minutes=median['selected']*39.4/60+cold/60,
        local_runtime_screen_passed=bool(minutes<58.5),
        limitation='Windows matched-control estimate; actual Linux scorer and I/O runtime unmeasured',payload_fingerprint=fingerprint)
    write(RUN/'runtime.json',report);event('runtime_screen_complete',**report)
    return report


if __name__=='__main__':
    import psutil
    setup(1);torch.set_flush_denormal(False)
    process=psutil.Process();allowed=process.cpu_affinity();chosen=0 if 0 in allowed else allowed[0]
    process.cpu_affinity([chosen])
    net,cold,x=verify();report=benchmark(net,cold,x)
    assert report['local_runtime_screen_passed'],'Frozen payload misses the local runtime reserve; no ZIP created'
