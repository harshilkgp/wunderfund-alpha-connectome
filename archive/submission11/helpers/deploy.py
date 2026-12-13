"""Export, independently verify and package the joint temporal model."""
from core import *
import ast,hashlib,importlib.util,json,shutil,time,zipfile
from threadpoolctl import threadpool_limits
from submission11.helpers.evaluate import candidates
from submission8.helpers.model import TemporalNet
from submission8.helpers.data import Reader,features,normalizer
from submission8.helpers.evaluate import calibrate
from utils import DataPoint


def load(stage):
    for name in ('legacy_gru','temporal_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('joint_'+stage.name,stage/'solution.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod.PredictionModel()
    finally:sys.path.pop(0)


def export(state,config):
    stage=ROOT/'submission11';model=JointNet();model.load_state_dict(state);model.eval()
    shutil.copy2(stage/'helpers/runtime.py',stage/'solution.py')
    for name in ('legacy_gru.py','temporal_net.py','network_weights.npz'):shutil.copy2(BASE/name,stage/name)
    p=stage/'legacy_gru.py';lines=p.read_text().splitlines();lines[0]='"""Both recurrent layers jointly fine-tuned through consecutive states."""';p.write_text('\n'.join(lines)+'\n')
    np.savez_compressed(stage/'legacy_weights.npz',**model.export_grus())
    def n(v):return v.detach().numpy().copy()
    np.savez_compressed(stage/'joint_weights.npz',coef=n(model.combine_weight),bias=n(model.combine_bias),
      adapt0=n(model.adapt[0].weight),adapt_b0=n(model.adapt[0].bias),adapt1=n(model.adapt[3].weight),adapt_b1=n(model.adapt[3].bias),
      scales=np.asarray(config['scales'],np.float32),powers=np.asarray(config['powers'],np.float32))
    files=['solution.py','legacy_gru.py','temporal_net.py','network_weights.npz','legacy_weights.npz','joint_weights.npz']
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return model,stage,files


def verify(model,stage,config):
    reader=Reader('valid');cnn=TemporalNet();cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)['model']);cnn.eval()
    norm=normalizer();stream=load(stage);records=[];saved=None;sample=None
    for g in (1,2,101,1001):
        x,_,_=reader.read(g);fixed=fixed_features(x);z=torch.zeros(1,1,128)
        with torch.no_grad():
            tcn=cnn(torch.from_numpy(features(x,norm)[None]))[0]
            raw=model(torch.from_numpy(x[None]),(z,z),torch.from_numpy(fixed[None]),tcn)[0].numpy()[0]
        expected=calibrate(raw,config);actual=np.zeros_like(expected)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=stream.predict(DataPoint(g,j,j>=99,row))
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
        np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-4,rtol=2e-4)
        rec=dict(group=g,max_error=float(abs(actual[99:]-expected[99:]).max()));records.append(rec)
        print(json.dumps(dict(phase='joint_stream_verify',**rec)),flush=True)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=x.copy()
    for j,row in enumerate(saved[0]):
        p=stream.predict(DataPoint(99991,j,j>=99,row))
        if j>=99:np.testing.assert_array_equal(p,saved[1][j])
        else:assert p is None
    # Both reference and stream use only current/past inputs. Perturbing the
    # suffix of an identical-length sequence must leave the prefix unchanged.
    changed=sample.copy();changed[768:]=np.random.default_rng(110107).normal(size=changed[768:].shape)
    def reference(x):
        ff=fixed_features(x);z=torch.zeros(1,1,128)
        with torch.no_grad():
            tt=cnn(torch.from_numpy(features(x,norm)[None]))[0]
            return model(torch.from_numpy(x[None]),(z,z),torch.from_numpy(ff[None]),tt)[0].numpy()[0]
    p=reference(sample);q=reference(changed);np.testing.assert_array_equal(p[:768],q[:768])
    f=fixed_features(sample)
    with torch.no_grad():tt=cnn(torch.from_numpy(features(sample,norm)[None]))[0]
    states=(torch.zeros(1,1,128),torch.zeros(1,1,128));pieces=[]
    with torch.no_grad():
        for start in range(0,20000,512):
            pp,states=model(torch.from_numpy(sample[None,start:start+512]),states,
                            torch.from_numpy(f[None,start:start+512]),tt[:,start:start+512]);pieces.append(pp.numpy()[0])
    np.testing.assert_allclose(np.concatenate(pieces),p,atol=2e-5,rtol=2e-5)
    return dict(deployed_rows_checked=80000,sequences=records,reset_repeatability='passed',
      future_suffix_prefix='passed',chunked_recurrence='passed',python311_syntax='passed',cpu_denormal_flush_disabled=True),sample


def benchmark(stage,x):
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity();process.cpu_affinity([allowed[0]])
    try:
        models=dict(selected=load(stage),public_model9=load(BASE))
        for model in models.values():
            for j,row in enumerate(x[:100]):model.predict(DataPoint(-1,j,j>=99,row))
        timing={k:[] for k in models}
        for repeat in range(3):
            for name in list(models)[::(-1 if repeat%2 else 1)]:
                torch.set_flush_denormal(False);start=time.perf_counter()
                for j,row in enumerate(x):models[name].predict(DataPoint(9000+repeat,j,j>=99,row))
                timing[name].append((time.perf_counter()-start)/20000*1e6)
        med={k:float(np.median(v)) for k,v in timing.items()};ratio=med['selected']/med['public_model9']
        clean=json.loads((ROOT/'runs/v10_spectral/stream_probe.json').read_text())['median']['public_model9']
        raw=med['selected']*39.4/60;calibrated=clean*ratio*39.4/60
        return dict(one_logical_cpu=allowed[0],one_blas_thread=True,cpu_denormal_flush_disabled=True,
           microseconds_per_row=timing,median_microseconds_per_row=med,ratio_to_public_model9=ratio,
           projected_raw_callback_minutes=raw,paired_reference_calibrated_callback_minutes=calibrated,
           reference_public_score=.65484,reference_clean_us=clean,
           local_runtime_screen_passed=bool(raw<55 or (ratio<1.08 and calibrated<55)),
           limitation='Local Windows timing or paired-control estimate, not Linux scorer runtime. All raw measurements retained.')
    finally:process.cpu_affinity(allowed)


def main():
    RUN.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1);torch.set_num_interop_threads(1);threadpool_limits(limits=1)
    config=json.loads((RUN/'frozen_selection.json').read_text());p=RUN/'audit_report.json'
    report=json.loads(p.read_text()) if p.exists() else None
    if not report or not report['quality_gate_passed']:
        outcome=dict(quality_gate_passed=False,selected_archive=str(ROOT/'submission7.zip'),reason='Joint model did not pass the frozen audit gate',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True);return
    states,_=candidates();model,stage,files=export(states[config['name']],config)
    checked,x=verify(model,stage,config);timing=benchmark(stage,x)
    (RUN/'runtime.json').write_text(json.dumps(timing,indent=2));checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission11',architecture='Both GRUs jointly fine-tuned with state-conditioned nonlinear expert correction and frozen causal CNN',
       initialization='Public-scored model9, score0.65484; new zero-initialized266->32->2 residual head',
       training='640 original fit sequences and469 valid groups%4==0,10748 windows/pass,4passes;1024own-state warmup plus256BPTT rows; absolute clipped targets and global fixed per-target denominators',
       scoring_mask_is_input=False,selected=config,validation=report,runtime=timing,
       public_score=None,requested_public_score=.67,requested_score_verified=False,
       dependencies=['numpy','scipy (Numba BLAS support)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));files+=['MODEL.json','verification.json']
    archive=ROOT/('submission11.zip' if timing['local_runtime_screen_passed'] else 'submission11_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    isolated=RUN/'isolated';isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    a,b=load(stage),load(isolated)
    for j,row in enumerate(x):
        point=DataPoint(101,j,j>=99,row);pa,pb=a.predict(point),b.predict(point)
        if j>=99:np.testing.assert_array_equal(pa,pb)
        else:assert pa is None and pb is None
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
      quality_gate_passed=True,local_runtime_screen_passed=timing['local_runtime_screen_passed'],
      isolated_rows_compared=20000,zip_crc='passed',public_score=None,requested_score_verified=False)
    if timing['local_runtime_screen_passed']:
        assert (ROOT/'submission7_0.65484.zip').exists();shutil.copy2(archive,ROOT/'submission7.zip');outcome['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
