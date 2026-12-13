"""Export the selected family and check its exact streaming archive."""
from pathlib import Path
import sys,os,ast,hashlib,importlib.util,json,shutil,time,zipfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import psutil
from threadpoolctl import threadpool_limits
from submission8.helpers.data import RUN,Reader,features,splits
from submission8.helpers.model import TemporalNet
from submission8.helpers.export import arrays,check
from submission8.helpers.joint import apply,legacy_data
from utils import DataPoint


def load(folder):
    for name in ('temporal_net','legacy_gru'):
        if name in sys.modules:sys.modules.pop(name)
    sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location('selected_tcn_'+folder.name,folder/'solution.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod.PredictionModel()
    finally:sys.path.pop(0)


def export(config,state,norm):
    stage=ROOT/'submission8';stage.mkdir(exist_ok=True)
    ensemble=config['family'] in ('ensemble','stacked')
    checked=check(state,norm,name='final_backbone_verify',config=None if ensemble else config)
    if ensemble:
        mapping={'runtime.py':'temporal_net.py','legacy_runtime.py':'legacy_gru.py',
                 ('stacked_runtime.py' if config['family']=='stacked' else 'ensemble_runtime.py'):'solution.py'}
        for source,target in mapping.items():shutil.copy2(stage/'helpers'/source,stage/target)
        np.savez_compressed(stage/'network_weights.npz',**arrays(state,norm))
        with np.load(ROOT/'runs/selection_v4/submission4_compiled/weights.npz') as z:weights={k:z[k] for k in z.files}
        weights['powers']=np.ones(2,np.float32);weights['scales']=np.ones(2,np.float32)
        np.savez_compressed(stage/'legacy_weights.npz',**weights)
        if config['family']=='stacked':
            np.savez(stage/'stack.npz',coef=np.asarray(config['stack_coef'],np.float32),bias=np.asarray(config['stack_bias'],np.float32),
                     scales=np.asarray(config['scales'],np.float32),powers=np.asarray(config['powers'],np.float32))
            combined_weights='stack.npz'
        else:
            np.savez(stage/'blend.npz',**{k:np.asarray(config[k],np.float32) for k in ('means','stds','blend','scales','powers')})
            combined_weights='blend.npz'
        files=['solution.py','temporal_net.py','legacy_gru.py','network_weights.npz','legacy_weights.npz',combined_weights]
    else:
        shutil.copy2(stage/'helpers/runtime.py',stage/'solution.py')
        shutil.copy2(RUN/'final_backbone_verify/weights.npz',stage/'weights.npz')
        files=['solution.py','weights.npz']
    for filename in files:
        if filename.endswith('.py'):ast.parse((stage/filename).read_text(),feature_version=(3,11))
    return stage,files,checked


def verify(stage,state,norm,config,checked):
    torch.set_flush_denormal(False)
    model=load(stage);net=TemporalNet();net.load_state_dict(state);net.eval();reader=Reader('valid')
    base=legacy_data() if config['family'] in ('ensemble','stacked') else None;records=[];saved=None
    for g in (1,2,101,1001):
        x,y,mask=reader.read(g)
        with torch.no_grad():new=net(torch.from_numpy(features(x,norm)[None]))[0].numpy()[0]
        actual=np.zeros((20000,2),np.float32);old=np.zeros_like(actual);stream_new=np.zeros_like(actual)
        start=time.perf_counter()
        for j,row in enumerate(x):
            p=model.predict(DataPoint(g,j,j>=99,row))
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
                if base is not None:
                    if model.old is not None:old[j]=model.old.output
                    if model.new is not None:stream_new[j]=model.new.output
        seconds=time.perf_counter()-start
        if base is not None:
            rows=np.union1d(np.flatnonzero(mask),np.arange(99,20000,20));a,b=base['starts'][g:g+2]
            np.testing.assert_array_equal(y[rows],base['y'][a:b])
            if model.old is not None:np.testing.assert_allclose(old[rows],base['raw'][a:b],atol=2e-5,rtol=2e-5)
            if model.new is not None:np.testing.assert_allclose(stream_new[99:],new[99:],atol=2e-4,rtol=2e-4)
        expected=apply(new,old,config)
        np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-4,rtol=2e-4)
        # Cached independently rolled-out historical predictions also verify
        # the complete ensemble, rather than only the combine operation.
        if base is not None and model.old is not None:
            expected_union=apply(new[rows],base['raw'][a:b],config)
            np.testing.assert_allclose(actual[rows],expected_union,atol=2e-4,rtol=2e-4)
        records.append(dict(group=g,max_error=float(abs(actual[99:]-expected[99:]).max()),
                            microseconds_per_row=seconds/20000*1e6))
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
    for j,row in enumerate(saved[0]):
        p=model.predict(DataPoint(88888,j,j>=99,row))
        if j>=99:np.testing.assert_array_equal(p,saved[1][j])
    checked.update(deployed_rows_checked=80000,deployed_sequences=records,deployed_reset_repeatability='passed',python_3_11_syntax='passed',cpu_denormal_flush_disabled=True)
    return checked,x


def benchmark(stage,x):
    from submission7.helpers.package_final import load as load_old
    torch.set_flush_denormal(False);threadpool_limits(1);process=psutil.Process();allowed=process.cpu_affinity();core=allowed[0]
    process.cpu_affinity([core])
    try:
        models=dict(selected=load(stage),previous_submission7=load_old(ROOT/'submission7')[1])
        for model in models.values():
            for j,row in enumerate(x[:100]):model.predict(DataPoint(-1,j,j>=99,row))
        times={name:[] for name in models}
        for rep in range(3):
            for name in list(models)[::(-1 if rep%2 else 1)]:
                torch.set_flush_denormal(False)
                start=time.perf_counter()
                for j,row in enumerate(x):models[name].predict(DataPoint(90000+rep,j,j>=99,row))
                times[name].append((time.perf_counter()-start)/20000*1e6)
        medians={name:float(np.median(v)) for name,v in times.items()}
        ratio=medians['selected']/medians['previous_submission7'];projection=medians['selected']*39.4/60
        result=dict(one_logical_cpu=core,one_blas_thread=True,cpu_denormal_flush_disabled=True,timings_us=times,median_us=medians,
            projected_callback_minutes_39400000_rows=projection,ratio_to_previous_submission7=ratio,
            previous_submission7_user_reported_public_score=.65298,
            local_runtime_screen_passed=bool(projection<55 or ratio<.95),
            limitation='Local Windows callback-only timing; excludes loading and scorer overhead. The prior submission completed platform scoring, but the new Linux server runtime remains unmeasured.')
        (RUN/'runtime.json').write_text(json.dumps(result,indent=2));return result
    finally:process.cpu_affinity(allowed)


def package(stage,files,checked,timing,config,report,x):
    checkpoint=torch.load(RUN/'checkpoint.pt',map_location='cpu',weights_only=False)
    fit,holdout=splits()
    assert checkpoint['sequence_epochs']==len(fit)*2
    for epoch in (0,1):assert set(checkpoint['done'][epoch])==set(fit)
    assert not set(fit)&set(holdout)
    promising=bool(report['audit_gain_vs_submission4']>0 and report['audit_gain_vs_submission7']>0 and
                   report['paired_sequence_bootstrap_gain_interval95'][0]>0 and report['every20_gain_vs_submission7']>0)
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    adapted=config['name'].startswith('adapt_');refitted=config['name'].startswith('refit_head_')
    training=dict(new_backbone_sequence_epochs=checkpoint['sequence_epochs'],new_backbone_target_rows=checkpoint['target_rows'],
        new_backbone_original_train_sequences_per_pass=len(fit),passes=2,new_backbone_original_train_holdout_sequences=len(holdout),
        new_backbone_initialization='Random; no organizer weights, hidden states or teacher predictions',
        new_network_supplied_validation_labels_used_for_training=adapted or refitted,
        temporal_encoder_supplied_validation_labels_used_for_training=adapted,
        output_head_supplied_validation_labels_used_for_training=adapted or refitted,
        historical_component='Frozen submission4, when selected; previously trained on all original training sequences',
        loss=checkpoint['loss'],model=checkpoint['architecture'])
    if adapted:
        passes=1 if config['name'].startswith('adapt_epoch1_') else 2
        training['selected_full_backbone_finetuning']=dict(passes=passes,sequences_per_pass=469,
            source='Supplied valid groups%4==0 only; excluded from selection and audit',peak_learning_rate=2e-5,
            loss='Mean (0.1 + 0.9*is_scored) * |clip(y,-2,2)| * (prediction-clip(y,-2,2))^2',
            mask_is_prediction_input=False)
    if config['name']=='late_average':
        averaged=torch.load(RUN/'late_average.pt',map_location='cpu',weights_only=False)
        training['late_parameter_average']=dict(samples=averaged['samples'],finished=averaged['finished'],rule=averaged['rule'])
    if refitted:
        training['selected_global_head_refit']=dict(
            **json.loads((RUN/'head_refit.json').read_text()),
            selected_correction_fraction=.5 if config['name'].endswith('half') else 1.)
    uses_new=(config['family']=='standalone' or
              (bool(np.any(abs(np.asarray(config['stack_coef'])[:,2:])>1e-6)) if config['family']=='stacked' else
               bool(np.any(np.asarray(config.get('blend',[0,0]))>0))))
    metadata=dict(candidate='submission8',new_backbone_used_in_predictions=uses_new,architecture='New causal gated dilated convolutional network, optionally blended with the earlier GRU',
        training=training,selected=config,validation=report,runtime=timing,locally_promising=promising,
        public_leaderboard_score=None,requested_public_score=.665,requested_score_verified=False,
        dependencies=['numpy','scipy (Numba BLAS support)','numba','threadpoolctl'],
        input_rule='Only current and preceding 112 feature values in the same sequence; reset all state at each new sequence')
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));files=files+['MODEL.json','verification.json']
    acceptable=promising and timing['local_runtime_screen_passed'] and uses_new
    archive=ROOT/('submission8.zip' if acceptable else 'submission8_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for filename in files:z.write(stage/filename,filename)
    assert archive.stat().st_size<20_000_000
    isolated=RUN/'isolated';isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(files);z.extractall(isolated)
    a,b=load(stage),load(isolated)
    for j,row in enumerate(x):
        point=DataPoint(1001,j,j>=99,row);pa=a.predict(point);pb=b.predict(point)
        if j<99:assert pa is None and pb is None
        else:np.testing.assert_array_equal(pa,pb)
    manifest=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        isolated_comparison_rows=20000,isolated_import='passed',zip_integrity='passed',locally_promising=promising,
        local_runtime_screen_passed=timing['local_runtime_screen_passed'],new_backbone_used_in_predictions=uses_new,files=files)
    if acceptable:
        previous=ROOT/'submission7.zip';backup=ROOT/'submission7_0.65298.zip'
        if previous.exists() and not backup.exists():
            prior_hash=hashlib.sha256(previous.read_bytes()).hexdigest()
            if prior_hash!='5b1893c6ef7fe8751be1bd7f356aa84c5bb0bd84aca27a0e509a5557697921e3':
                raise ValueError('Previous submission7.zip changed; refusing to overwrite it without preserving its identity')
            shutil.copy2(previous,backup)
        shutil.copy2(archive,previous);manifest['requested_filename']=str(previous);manifest['previous_archive_backup']=str(backup)
    (RUN/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest
