"""Verify and package only a recurrent model that beats the frozen TCN model."""
from core import *
import ast,hashlib,importlib.util,json,shutil,time,zipfile
from types import SimpleNamespace
import psutil
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission2.helpers.improve_model import read_group
from submission9.helpers.evaluate import states,full_prediction,apply


def load(stage):
    for name in ('temporal_net','legacy_gru'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('recurrent_'+stage.name,stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)


def export(config):
    model=RecurrentModel();model.upper.load_state_dict(states()[config['name']]);model.eval()
    weights=model.export_weights();stage=ROOT/'submission9';files=[]
    if config['family']=='gru':
        shutil.copy2(ROOT/'submission8/legacy_gru.py',stage/'solution.py')
        weights['scales']=np.asarray(config['scales'],np.float32)
        weights['powers']=np.asarray(config['powers'],np.float32)
        files=['solution.py','legacy_weights.npz']
    else:
        for filename in ('solution.py','legacy_gru.py','temporal_net.py','network_weights.npz'):
            shutil.copy2(ROOT/f'submission8/{filename}',stage/filename)
        np.savez(stage/'stack.npz',coef=np.asarray(config['stack_coef'],np.float32),
                 bias=np.asarray(config['stack_bias'],np.float32),scales=np.asarray(config['scales'],np.float32),
                 powers=np.asarray(config['powers'],np.float32))
        files=['solution.py','legacy_gru.py','temporal_net.py','network_weights.npz','stack.npz','legacy_weights.npz']
    np.savez_compressed(stage/'legacy_weights.npz',**weights)
    for filename in files:
        if filename in ('solution.py','legacy_gru.py'):
            path=stage/filename
            path.write_text(path.read_text().replace('Preallocated raw submission4 GRU for a new-backbone ensemble.',
                     'Causal GRU with an upper recurrent layer fine-tuned through consecutive states.'))
    for filename in files:
        if filename.endswith('.py'):ast.parse((stage/filename).read_text(),feature_version=(3,11))
    return model,stage,files


def verify(config,model,stage):
    from submission8.helpers.model import TemporalNet
    from submission8.helpers.data import features
    torch.set_flush_denormal(False)
    net=TemporalNet();net.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)['model']);net.eval()
    with np.load(ROOT/'runs/v8_tcn/normalizer.npz') as z:norm={k:z[k] for k in z.files}
    upper=upper_session(model.export_weights());encoder=baseline_encoder()
    reader=pq.ParquetFile(ROOT/'datasets/valid.parquet',memory_map=True)
    stream=load(stage);records=[];saved=None;sample=None
    for group in (1,2,101,1001):
        table,seq,need,x,y=read_group(reader,group)
        lower,_=encode(encoder,x);fixed=fixed_features(x)
        raw=full_prediction(lower,fixed,upper,model)
        with torch.no_grad():cnn=net(torch.from_numpy(features(x,norm)[None]))[0].numpy()[0]
        expected=apply(raw,cnn,config);actual=np.zeros_like(expected)
        # ORT uses its own denormal setting. Restore the ordinary CPU setting
        # immediately before testing the deployed callback.
        torch.set_flush_denormal(False)
        for i,row in enumerate(x):
            pred=stream.predict(SimpleNamespace(seq_ix=seq,step_in_seq=i,need_prediction=bool(need[i]),state=row))
            if not need[i]:assert pred is None
            else:
                assert pred.shape==(2,) and pred.dtype==np.float32 and np.isfinite(pred).all()
                actual[i]=pred
        np.testing.assert_allclose(actual[need],expected[need],atol=2e-4,rtol=2e-4)
        records.append(dict(group=group,max_error=float(abs(actual[need]-expected[need]).max())))
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if group==101:sample=x.copy()
    for i,row in enumerate(saved[0]):
        p=stream.predict(SimpleNamespace(seq_ix=999991,step_in_seq=i,need_prediction=i>=99,state=row))
        if i>=99:np.testing.assert_array_equal(p,saved[1][i])
        else:assert p is None
    # Verify the reference implementation is causal after all training changes.
    altered=sample.copy();altered[768:]=np.random.default_rng(82114).normal(size=altered[768:].shape)
    l0,_=encode(encoder,sample);l1,_=encode(encoder,altered)
    f0=fixed_features(sample);f1=fixed_features(altered)
    p0=full_prediction(l0,f0,upper,model);p1=full_prediction(l1,f1,upper,model)
    np.testing.assert_array_equal(p0[:768],p1[:768])
    # A chunk boundary must not reset the new recurrent memory.
    final=np.zeros((1,1,128),np.float32);chunks=[]
    for start in range(0,20000,512):
        hh,final=upper.run(['hidden','final'],{'lower':l0[start:start+512,None],'initial':final})
        chunks.append(hh[:,0,0])
    with torch.no_grad():chunk_pred=model.readout(torch.from_numpy(np.concatenate(chunks)[None]),torch.from_numpy(f0[None])).numpy()[0]
    np.testing.assert_allclose(chunk_pred,p0,atol=2e-5,rtol=2e-5)
    result=dict(deployed_rows_checked=80000,sequences=records,sequence_reset_repeatability='passed',
       future_perturbation_prefix='passed',chunked_recurrence='passed',python_3_11_syntax='passed',
       cpu_denormal_flush_disabled=True)
    return result,sample


def benchmark(stage,x):
    from submission7.helpers.package_final import load as load_previous
    torch.set_flush_denormal(False);threadpool_limits(limits=1)
    process=psutil.Process();allowed=process.cpu_affinity();core=allowed[0]
    process.cpu_affinity([core])
    try:
        models=dict(selected=load(stage),previous8=load(ROOT/'submission8'),
                    user_scored_submission7=load_previous(ROOT/'submission7')[1])
        for model in models.values():
            for i,row in enumerate(x[:100]):model.predict(SimpleNamespace(seq_ix=-1,step_in_seq=i,need_prediction=i>=99,state=row))
        timings={name:[] for name in models}
        for repeat in range(3):
            for name in list(models)[::(-1 if repeat%2 else 1)]:
                torch.set_flush_denormal(False)
                start=time.perf_counter()
                for i,row in enumerate(x):models[name].predict(SimpleNamespace(seq_ix=90000+repeat,step_in_seq=i,need_prediction=i>=99,state=row))
                timings[name].append((time.perf_counter()-start)/20000*1e6)
        medians={name:float(np.median(v)) for name,v in timings.items()}
        minutes=medians['selected']*39.4/60
        return dict(one_logical_cpu=core,one_blas_thread=True,cpu_denormal_flush_disabled=True,
            microseconds_per_row=timings,median_microseconds_per_row=medians,
            projected_callback_minutes_39400000_rows=minutes,
            local_runtime_screen_passed=bool(minutes<55 or medians['selected']<.95*medians['user_scored_submission7']),
            limitation='Windows callback-only timing; scoring-container and full-scorer runtime unmeasured.')
    finally:process.cpu_affinity(allowed)


def controlled_runtime(timing,stage):
    """Retain raw failure and calibrate ONLY an unchanged graph to two controls.

    This is a local estimate, never a claim that the Linux scorer was timed.
    Both controls must show the same large host-wide slowdown. Executable code,
    layer sizes and the entire TCN payload must match the earlier measured model.
    """
    result=dict(timing)
    result['raw_local_runtime_screen_passed']=bool(timing['local_runtime_screen_passed'])
    if timing['local_runtime_screen_passed']:return result
    previous=ROOT/'submission8'
    def executable(path):
        tree=ast.parse(path.read_text())
        if tree.body and isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str):
            tree.body.pop(0)
        return ast.dump(tree,include_attributes=False)
    same=all(executable(stage/name)==executable(previous/name) for name in ('solution.py','legacy_gru.py','temporal_net.py'))
    same &= (stage/'network_weights.npz').read_bytes()==(previous/'network_weights.npz').read_bytes()
    with np.load(stage/'legacy_weights.npz') as new,np.load(previous/'legacy_weights.npz') as old:
        same &= set(new.files)==set(old.files)
        for name in old.files:
            same &= new[name].shape==old[name].shape and new[name].dtype==old[name].dtype
            if name not in ('w1','r1','b1'):same &= np.array_equal(new[name],old[name])
    if not same:
        result['paired_control_calibration']=dict(accepted=False,reason='Inference graph or shapes differ from reference8')
        return result
    clean=json.loads((ROOT/'runs/v8_tcn/runtime.json').read_text())
    controls={'previous8':clean['median_us']['selected'],
              'user_scored_submission7':clean['median_us']['previous_submission7']}
    measured=timing['median_microseconds_per_row'];selected=measured['selected']
    slowdown={name:measured[name]/value for name,value in controls.items()}
    estimates={name:selected/measured[name]*value*39.4/60 for name,value in controls.items()}
    consistent=max(slowdown.values())/min(slowdown.values())<1.1
    clear_slowdown=min(slowdown.values())>1.25
    source_checks=bool(clean['one_blas_thread'] and clean['cpu_denormal_flush_disabled'] and
                       clean['one_logical_cpu']==timing['one_logical_cpu'])
    accepted=bool(same and consistent and clear_slowdown and source_checks and max(estimates.values())<55)
    result['paired_control_calibration']=dict(accepted=accepted,inference_graph_and_tensor_shapes_identical_to_previous8=bool(same),
        new_upper_weights_and_stack_coefficients_only=True,reference_clean_median_us=controls,
        unchanged_control_host_slowdown=slowdown,control_slowdown_agrees_within_10_percent=consistent,
        calibrated_callback_minutes_39400000_rows=estimates,
        conservative_calibrated_callback_minutes=max(estimates.values()),
        basis='Same-machine, same logical CPU, same BLAS/denormal setting; normalize candidate/control ratios to the earlier clean control timings. Both unchanged controls slowed >25% and must agree within 10%; unchanged inference graph; both calibrated medians must be below55 minutes.',
        limitation='A paired-control local estimate. Raw timings are retained above. Linux scoring-container runtime remains unmeasured.')
    result['local_runtime_screen_passed']=accepted
    result['runtime_screen_basis']='paired-control calibration' if accepted else 'raw timing failed; calibration rejected'
    return result


def document(outcome,config=None,report=None):
    text='# Causal recurrent fine-tuning after the convolutional experiment\n\n'
    text+='The previous user-reported public score is **0.65298**. A public score above **0.6650 has not been verified**.\n\n'
    text+='The new experiment changes the upper GRU recurrent weights. The lower GRU and the exact submission4 linear/nonlinear readout stay fixed. Each training example runs 1,024 burn-in rows with its own updated recurrent state, followed by 256 consecutive rows of backpropagation through time. The initial state before burn-in comes from the original GRU; there is no teacher state substitution during the window. Validation always runs from zero through complete 20,000-row sequences.\n\n'
    text+='A fixed seed chooses 640 original training sequences outside the earlier new-network holdout, with eight windows per sequence. The historical GRU/readout had already used all original training labels; that split is not an independent evaluation of this inherited model. Another 469 validation groups `%4==0` supply twelve windows each. The upper GRU fits 10,748 windows for two passes: 5,502,976 supervised row passes and 27,514,880 context row passes. Absolute clipped targets weight squared error. Original row weights are 0.2; validation fitting row weights are `0.1 + 0.9*is_scored`. Fixed global per-target loss denominators balance the targets without normalizing weights separately for each sequence. The mask is never an inference input.\n\n'
    text+='Six recurrent checkpoints (two passes, raw/moving-average/half-parameter updates) and the unchanged control are compared on 468 complete validation groups `%4==2`. Candidate families are one GRU or a four-forecast stack with the independently initialized causal convolutional model. Two-fold predictions within the selection groups select stacked settings; final combination coefficients refit on selection groups. Each target must match the old submission4 score on every-20th-event selection samples. Settings freeze before the 936 odd-sequence audit. Supplied validation was examined during earlier development, so this audit is not a fresh hidden benchmark.\n\n'
    if report:
        text+='| Same 936-sequence audit | Previous user-scored model | New TCN candidate | Recurrent candidate |\n|---|---:|---:|---:|\n'
        text+=f"| Official mask | {report['previous7']['weighted_pearson']:.9f} | {report['previous8']['weighted_pearson']:.9f} | {report['official']['weighted_pearson']:.9f} |\n"
        text+=f"| Every 20th event | {report['previous7_every20']['weighted_pearson']:.9f} | {report['previous8_every20']['weighted_pearson']:.9f} | {report['every20']['weighted_pearson']:.9f} |\n\n"
        text+=f"The paired 2,000-sequence-bootstrap 95% interval for the official gain over the new TCN candidate is {report['paired_sequence_bootstrap_gain_vs_previous8_interval95']}. This measures variation within supplied sequences; it does not cover leaderboard distribution shift.\n\n"
    text+='Final outcome:\n\n```json\n'+json.dumps(outcome,indent=2)+'\n```\n\n'
    text+='Reproduction: `venv\\Scripts\\python.exe submission9\\helpers\\train.py`, then `submission9\\helpers\\evaluate.py`, then `submission9\\helpers\\deploy.py`. Training and prediction caches resume without repeating completed work. Development code and the large training cache are not included in any submission archive.\n'
    (ROOT/'SUBMISSION9_WORKLOG.md').write_text(text)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);threadpool_limits(limits=1)
    config=json.loads((RUN/'frozen_selection.json').read_text())
    report_path=RUN/'audit_report.json';report=json.loads(report_path.read_text()) if report_path.exists() else None
    if report is None or not report['quality_gate_passed']:
        outcome=dict(selected_archive=str(ROOT/'submission7.zip'),selected_model='submission8',
             reason='Recurrent fine-tuning did not pass the stricter local improvement gate against submission8.',
             recurrent_quality_gate_passed=False,public_leaderboard_score=None,requested_score_verified=False)
        (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));document(outcome,config,report)
        print(json.dumps(outcome),flush=True);return
    model,stage,files=export(config)
    checked,x=verify(config,model,stage);timing=controlled_runtime(benchmark(stage,x),stage)
    (RUN/'runtime.json').write_text(json.dumps(timing,indent=2))
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission9',architecture='Upper-GRU causal BPTT, optionally stacked with new causal dilated convolutional network',
       training=json.loads((RUN/'cache_plan.json').read_text())|dict(records='See development cache_plan.json; excluded from deployment',original_holdout_excluded='See development cache_plan.json'),
       selected=config,validation=report,runtime=timing,public_leaderboard_score=None,
       requested_public_score=.665,requested_score_verified=False,
       dependencies=['numpy','scipy (Numba BLAS support)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));files+=['MODEL.json','verification.json']
    archive=ROOT/('submission9.zip' if timing['local_runtime_screen_passed'] else 'submission9_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for filename in files:z.write(stage/filename,filename)
    assert archive.stat().st_size<20_000_000
    isolated=RUN/'isolated';isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)
        z.extractall(isolated)
    a,b=load(stage),load(isolated)
    for i,row in enumerate(x):
        point=SimpleNamespace(seq_ix=101,step_in_seq=i,need_prediction=i>=99,state=row)
        pa,pb=a.predict(point),b.predict(point)
        if i>=99:np.testing.assert_array_equal(pa,pb)
        else:assert pa is None and pb is None
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        isolated_comparison_rows=20000,zip_integrity='passed',isolated_import='passed',
        recurrent_quality_gate_passed=True,local_runtime_screen_passed=timing['local_runtime_screen_passed'],
        public_leaderboard_score=None,requested_score_verified=False)
    if timing['local_runtime_screen_passed']:
        target=ROOT/'submission7.zip'
        # The user-scored historical archive and the TCN archive both stay saved.
        assert (ROOT/'submission7_0.65298.zip').exists() and (ROOT/'submission8.zip').exists()
        shutil.copy2(archive,target);outcome['selected_archive']=str(target)
        readme=ROOT/'README.md';text=readme.read_text()
        opening=f'''## Latest candidate: recurrent training, {time.strftime('%Y-%m-%d')}

The requested [submission7.zip](submission7.zip) now contains the recurrent
candidate; [submission9.zip](submission9.zip) is identical. The prior
[TCN candidate](submission8.zip) and the user-scored
[0.65298 model](submission7_0.65298.zip) are preserved.

Upper-GRU weights now train through their own consecutive states. On the same
936 audit sequences, this candidate scores {report['official']['weighted_pearson']:.6f},
compared with {report['previous8']['weighted_pearson']:.6f} for the TCN candidate.
The public score is unknown; **0.6650 has not been verified**. See the
[recurrent worklog](SUBMISSION9_WORKLOG.md).

'''
        previous='## Latest candidate: new TCN, 2026-10-21'
        if previous in text:text=text.replace(previous,'## Previous candidate: new TCN, 2026-10-21',1)
        text=text.replace('The requested [submission7.zip](submission7.zip) now contains the new backbone\ncandidate; [submission8.zip](submission8.zip) is an identical copy.',
                          'The [submission8.zip](submission8.zip) archive contains the earlier new-backbone\ncandidate.')
        if '## Latest candidate: recurrent training' not in text:text=text.replace('\n\n','\n\n'+opening,1)
        readme.write_text(text)
    else:outcome['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));document(outcome,config,report)
    print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
