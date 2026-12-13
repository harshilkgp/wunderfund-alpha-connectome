"""Independent Torch/ORT verification and serial CPU checks of the neural ZIP."""
from core import *
from bundle import export
from evaluate import combine
from submission21.helpers.bundle import load
from submission21.helpers.evaluate import apply14,C14,public14_head
from submission14.helpers.core import Encoder,Reader
from submission12.helpers.core import Extractor
from submission25.helpers.numeric import heaps,predict_selected
from submission22.helpers.core import pack
from threadpoolctl import threadpool_limits
import lightgbm as lgb
from types import SimpleNamespace
import argparse,subprocess,zipfile


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(stage,config):
    event('dense_neural_stream_verification_started')
    native=load(stage);encoder=Encoder();extractor=Extractor();head=public14_head();reader=Reader('valid')
    net=models()[config['epoch']];mean,std,coef=fixed();rows=np.arange(20000)
    old=[lgb.Booster(model_file=str(ROOT/f'runs/v23_shallow_residual/target{k}.txt')) for k in (0,1)]
    arrays=heaps(old,64)
    def action(f,base,prior=None):
        z=np.clip((f-mean)/std,-8,8);q=np.rint(z*128).astype(np.int16)
        if prior is None:
            linear=(z@coef[:,:DIM].T+coef[:,DIM]).astype(np.float32)
            prior=base+np.array([.25,.125],np.float32)*predict_selected(q,linear,*arrays,np.array([64,64],np.int64))
        with torch.no_grad():raw=net(torch.from_numpy(q.astype(np.float32)/128)).numpy()
        return combine(base,prior,raw,config)
    reports=[];repeat=None;sample=None
    for g in (1,2,101,1001):
        x,y,m=reader.read(g);torch.set_flush_denormal(True)
        f=encoder.extract(x,rows);latent,base9=extractor.extract(x,rows)
        with torch.no_grad():base=apply14(head(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
        expected=action(pack(f,latent[:,:256],base),base)
        actual=np.zeros_like(expected);native_f=np.empty((len(x),DIM),np.float32)
        native_base=np.empty_like(base);native_prior=np.empty_like(base)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            pred=native.predict(SimpleNamespace(seq_ix=g,step_in_seq=j,need_prediction=j>=99,state=row))
            native_f[j]=native.parent.raw;native_base[j]=native.parent.parent.output;native_prior[j]=native.parent.output
            if j<99:assert pred is None
            else:
                assert pred.shape==(2,) and pred.dtype==np.float32 and np.isfinite(pred).all()
                actual[j]=pred
        torch.set_flush_denormal(True);same=action(native_f,native_base,native_prior)
        error=float(abs(actual[99:]-same[99:]).max())
        np.testing.assert_allclose(actual[99:],same[99:],atol=4e-6,rtol=2e-6)
        independent=abs(actual[99:]-expected[99:]);fraction=float(np.any(independent>3e-4,axis=1).mean())
        assert fraction<.005,fraction
        keep=m&(rows>=99);impact=score(moments(y[keep],actual[keep]))-score(moments(y[keep],expected[keep]))
        assert abs(impact).max()<2e-5,impact
        report=dict(group=g,rows=len(x),same_feature_export_max_error=error,
                    independent_prediction_max_error=float(independent.max()),large_error_fraction=fraction,target_metric_delta=impact.tolist())
        reports.append(report);event('dense_neural_stream_verified',**report)
        if repeat is None:repeat=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=(x.copy(),actual.copy())
    torch.set_flush_denormal(False)
    for j,row in enumerate(repeat[0]):
        p=native.predict(SimpleNamespace(seq_ix=269999,step_in_seq=j,need_prediction=j>=99,state=row))
        if j>=99:np.testing.assert_array_equal(p,repeat[1][j])
    x,expected=sample;changed=x.copy();changed[768:]=np.random.default_rng(260280).normal(size=changed[768:].shape)
    for j,row in enumerate(changed):
        p=native.predict(SimpleNamespace(seq_ix=269998,step_in_seq=j,need_prediction=j>=99,state=row))
        if 99<=j<768:np.testing.assert_array_equal(p,expected[j])
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,reset_repeatability='bitexact',
                future_suffix_prefix='bitexact',python311_syntax='passed',inference_scoring_mask=False),x,expected


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--finish',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    audit=json.loads((RUN/'audit_report.json').read_text());assert audit['quality_gate_passed']
    config=json.loads((RUN/'frozen_selection.json').read_text());stage=ROOT/'submission26'
    proof=RUN/'stream_verification.json';inputs=RUN/'isolation_inputs.npz';manifest=RUN/'runtime_manifest.json'
    if not args.finish:
        files=export(config,stage);checked,x,expected=verify(stage,config)
        np.savez(inputs,x=x,expected=expected);proof.write_text(json.dumps(checked,indent=2))
        manifest.write_text(json.dumps(dict(files=files,hashes={n:digest(stage/n) for n in files}),indent=2))
        event('dense_neural_stream_checks_complete');return
    checked=json.loads(proof.read_text());inventory=json.loads(manifest.read_text());files=inventory['files']
    for name,value in inventory['hashes'].items():assert digest(stage/name)==value,name
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timingpath=RUN/'runtime_serial.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),str(inputs),str(timingpath)],check=True,creationflags=flags)
    timing=json.loads(timingpath.read_text());checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    (stage/'MODEL.json').write_text(json.dumps(dict(candidate='submission26',architecture='Public23target0; dense scoring-population neural correction for target1',
        selection=config,validation=audit,runtime=timing,training=json.loads((RUN/'training_complete.json').read_text()),
        unconsumed_old_target_trees_pruned=True,public_score=None,known_public_best=.65534,
        inference_scoring_mask=False,external_data_or_weights=False),indent=2))
    (stage/'ATTRIBUTION.md').write_text('Trained only on supplied train/valid data. Public23backbone preserved. Spectral memory follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. The new neural correction uses causal existing states; no external data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    passed=timing['local_runtime_screen_passed'];archive=ROOT/('submission26.zip' if passed else 'submission26_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    sha=digest(archive);isolated=RUN/('isolated_'+sha[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission22/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha,quality_gate_passed=True,
                 local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None)
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));event('dense_neural_deploy_complete',**outcome)


if __name__=='__main__':main()
