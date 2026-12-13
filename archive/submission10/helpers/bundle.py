"""Export and CPU-screen actual online spectral ensemble implementations."""
from .common import *
import ast,shutil,importlib.util
from submission10.helpers.export import arrays
from utils import DataPoint


def load(stage):
    for name in ('legacy_gru','temporal_net','spectral_net','backbone','fused','stacking'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('spectral_stage_'+stage.name,stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)


def export_stage(model,config,control,stage):
    stage.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/'submission10/helpers/ensemble_runtime.py',stage/'solution.py')
    shutil.copy2(ROOT/'submission10/helpers/runtime.py',stage/'spectral_net.py')
    shutil.copy2(ROOT/'submission10/helpers/stacking.py',stage/'stacking.py')
    np.savez_compressed(stage/'spectral_weights.npz',**arrays(model,normalizer()))
    gated=config['family'].endswith('_gated');joint=config['family'].startswith('joint_');n=6 if joint else 4
    default=np.zeros((2,n+8+8*n if gated else n),np.float32);default[0,n-2]=default[1,n-1]=1
    coef=np.asarray(config.get('coef',default),np.float32);assert coef.shape==default.shape
    bias=np.asarray(config.get('bias',[0,0]),np.float32)
    np.savez_compressed(stage/'ensemble.npz',family=np.asarray(config['family']),fused=np.asarray(config.get('fused',False)),coef=coef,bias=bias,
      scales=np.asarray(config.get('scales',[1,1]),np.float32),powers=np.asarray(config.get('powers',[1,1]),np.float32),
      a_mean=np.asarray(config.get('a_mean',np.zeros(8)),np.float32),a_std=np.asarray(config.get('a_std',np.ones(8)),np.float32),gated=np.asarray([gated],np.int8))
    files=['solution.py','spectral_net.py','spectral_weights.npz','ensemble.npz','stacking.py'];family=config['family']
    if family in ('control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated'):
        source=PUBLIC if joint else Path(control['path']);source_name='submission9' if joint else control['source']
        shutil.copy2(source/'solution.py',stage/'backbone.py');files+=['backbone.py']
        if config.get('fused',False):
            shutil.copy2(ROOT/'submission10/helpers/fused_runtime.py',stage/'fused.py');files+=['fused.py']
        extra=['legacy_gru.py','temporal_net.py','legacy_weights.npz','network_weights.npz',
               {'submission9':'stack.npz','submission11':'joint_weights.npz','submission12':'fusion_weights.npz'}[source_name]]
    elif family=='gru_spectral':source=PUBLIC;extra=['legacy_gru.py','legacy_weights.npz']
    elif family=='tcn_spectral':source=PUBLIC;extra=['temporal_net.py','network_weights.npz']
    elif family=='spectral':extra=[];source=PUBLIC
    else:raise ValueError(family)
    for name in extra:shutil.copy2(source/name,stage/name)
    files+=extra
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def benchmark(stages,x,repeats=3):
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
    paused=None
    # Pause only our own independent trainer during final CPU measurements;
    # its state and optimizer stay intact, and finally ALWAYS resumes it.
    try:
        try:
            path=RUN/'status.json'
            if path.exists():
                status=json.loads(path.read_text())
                if status.get('phase')=='spectral_training' and status.get('pid')!=os.getpid():
                    candidate=psutil.Process(status['pid']);expected=(ROOT/'submission10/helpers/train.py').resolve()
                    if any(Path(arg).resolve()==expected for arg in candidate.cmdline()[1:] if not arg.startswith('-')):
                        paused=candidate;candidate.suspend()
        except (psutil.Error,OSError,ValueError,json.JSONDecodeError):pass
        models={};startup={}
        for name,path in list(stages.items())+[('public_model9',PUBLIC)]:
            event('runtime_variant_initializing',variant=name)
            start=time.perf_counter();net=load(path)
            for j,row in enumerate(x[:100]):net.predict(DataPoint(-1,j,j>=99,row))
            models[name]=net;startup[name]=time.perf_counter()-start
            event('runtime_variant_ready',variant=name,cold_seconds=round(startup[name],2))
        timing={k:[] for k in models}
        for repeat in range(repeats):
            for name in list(models)[::(-1 if repeat%2 else 1)]:
                torch.set_flush_denormal(False);start=time.perf_counter()
                for j,row in enumerate(x):models[name].predict(DataPoint(7000+repeat,j,j>=99,row))
                timing[name].append((time.perf_counter()-start)/len(x)*1e6)
        med={k:float(np.median(v)) for k,v in timing.items()}
        clean=json.loads((RUN/'stream_probe.json').read_text())['median']['public_model9'];result={}
        for name in stages:
            ratio=med[name]/med['public_model9'];raw=med[name]*39.4/60;estimate=clean*ratio*39.4/60
            effective=min(raw,estimate);cold_minutes=startup[name]/60
            result[name]=dict(median_us=med[name],ratio_to_public_model9=ratio,projected_raw_callback_minutes=raw,
                paired_reference_calibrated_callback_minutes=estimate,
                cold_initialization_and_jit_seconds=startup[name],effective_callback_plus_initialization_minutes=effective+cold_minutes,
                local_runtime_screen_passed=bool(effective<56.5 and effective+cold_minutes<58.5))
        return dict(one_logical_cpu=allowed[0],one_blas_thread=True,denormal_flush_disabled=True,
          owned_background_trainer_suspended_during_measurement=paused.pid if paused is not None else None,
          microseconds_per_row=timing,median_microseconds_per_row=med,cold_initialization_and_jit_seconds=startup,reference_clean_public9_us=clean,
          callback_budget_minutes=56.5,results=result,
          limitation='Windows callbacks/cold setup and paired-public9 estimates; actual Linux scorer/I/O unmeasured. Callback<=56.5min and callback+cold setup<=58.5min, reserving>=1.5min for I/O/scoring.')
    finally:
        try:process.cpu_affinity(allowed)
        finally:
            if paused is not None:
                try:paused.resume()
                except psutil.Error:pass


def runtime_screen(states,model_config,control):
    path=RUN/'family_runtime.json'
    if path.exists():return json.loads(path.read_text())
    model=SpectralNet(**model_config);name='adapt_epoch2_ema' if 'adapt_epoch2_ema' in states else 'epoch2_ema'
    model.load_state_dict(states[name]);model.eval();families=('spectral','gru_spectral','tcn_spectral','control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated')
    stages={}
    for family in families:
        stage=RUN/'runtime_screen'/family;export_stage(model,dict(family=family),control,stage);stages[family]=stage
    for family in ('control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated'):
        stage=RUN/'runtime_screen'/(family+'_fused')
        export_stage(model,dict(family=family,fused=True),control,stage);stages[family+'_fused']=stage
    reader=Reader('valid');x,_,_=reader.read(0);del reader
    event('spectral_family_runtime_screen',families=list(families))
    report=benchmark(stages,x);report['weight_state']=name
    report['control_dispatch_variants']={}
    for family in ('control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated'):
        generic=report['results'][family];fused=report['results'].pop(family+'_fused')
        variants=[(False,generic),(True,fused)];feasible=[v for v in variants if v[1]['local_runtime_screen_passed']]
        best=min(feasible or variants,key=lambda v:v[1]['median_us'])
        report['control_dispatch_variants'][family]=dict(generic=generic,fused=fused)
        report['results'][family]=dict(**best[1],fused=best[0])
    path.write_text(json.dumps(report,indent=2));event('spectral_family_runtime_complete',results=report['results'])
    return report
