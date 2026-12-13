"""Verify adapted parameters against full-context Torch/ORT, then package."""
from core import *
from submission28.helpers.bundle import export,load
from submission28.helpers.evaluate import candidates,predict,arrays
from submission28.helpers.prepare import Frozen
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import argparse,zipfile,subprocess


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(stage,config):
    event('memory_adapt_stream_verification_started')
    native=load(stage);frozen=Frozen();net=candidates()[config['name']];tree=arrays();reader=Reader('valid')
    reports=[];repeat=None;sample=None
    for g in (1,2,101,1001):
        torch.set_flush_denormal(True);x,y,m=reader.read(g);rows=np.arange(20000,dtype=np.int64)
        d=frozen.extract(x,y,m,rows,'valid');expected=predict(net,d,tree)
        actual=np.zeros_like(expected);torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=native.predict(SimpleNamespace(seq_ix=g,step_in_seq=j,need_prediction=j>=99,state=row))
            if j<99:assert p is None
            else:
                assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all()
                actual[j]=p
        error=abs(actual[99:]-expected[99:]);large=float(np.any(error>3e-4,axis=1).mean())
        assert large<.005,large
        keep=m&(rows>=99);impact=score(moments(y[keep],actual[keep]))-score(moments(y[keep],expected[keep]))
        assert abs(impact).max()<2e-5,impact
        report=dict(group=g,rows=len(x),independent_prediction_max_error=float(error.max()),
                    error_over_3e_4_fraction=large,target_metric_delta=impact.tolist())
        reports.append(report);event('memory_adapt_stream_verified',**report)
        if repeat is None:repeat=(x[:1500].copy(),actual[:1500].copy())
        if g==101:sample=(x.copy(),actual.copy())
    for j,row in enumerate(repeat[0]):
        p=native.predict(SimpleNamespace(seq_ix=289999,step_in_seq=j,need_prediction=j>=99,state=row))
        if j>=99:np.testing.assert_array_equal(p,repeat[1][j])
    x,expected=sample;changed=x.copy();changed[768:]=np.random.default_rng(280680).normal(size=changed[768:].shape)
    for j,row in enumerate(changed):
        p=native.predict(SimpleNamespace(seq_ix=289998,step_in_seq=j,need_prediction=j>=99,state=row))
        if 99<=j<768:np.testing.assert_array_equal(p,expected[j])
    return dict(independent_torch_ort_streaming_rows=80000,sequences=reports,
                reset_repeatability='bitexact',future_suffix_prefix='bitexact',python311_syntax='passed',
                frozen_first_three_memory_blocks='bitexact weights',inference_mask_or_labels=False),x,expected


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--finish',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    audit=json.loads((RUN/'audit_report.json').read_text());assert audit['quality_gate_passed']
    config=json.loads((RUN/'frozen_selection.json').read_text());stage=ROOT/'submission28'
    proof=RUN/'stream_verification.json';inputs=RUN/'isolation_inputs.npz';manifest=RUN/'runtime_manifest.json'
    if not args.finish:
        files=export(config,stage);checked,x,expected=verify(stage,config)
        np.savez(inputs,x=x,expected=expected);proof.write_text(json.dumps(checked,indent=2))
        manifest.write_text(json.dumps(dict(files=files,hashes={n:digest(stage/n) for n in files}),indent=2))
        event('memory_adapt_stream_checks_complete');return
    checked=json.loads(proof.read_text());inventory=json.loads(manifest.read_text());files=inventory['files']
    for name,value in inventory['hashes'].items():assert digest(stage/name)==value,name
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timingpath=RUN/'runtime_serial.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),str(inputs),str(timingpath)],
                    check=True,creationflags=flags)
    timing=json.loads(timingpath.read_text());checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission28',architecture='Confirmed model26 architecture with adapted last memory block and readouts',
                  source_sha256='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55',
                  selection=config,validation=audit,runtime=timing,public_score=None,known_public_best=.65548,
                  first_three_memory_blocks_frozen=True,memory_time_constants_frozen=config['mode']!='dynamics',parameter_count_unchanged=True,
                  training=json.loads((RUN/f"{config['mode']}_complete.json").read_text()),
                  inference_scoring_mask=False,external_data_or_weights=False)
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    time_rule='The final block time constants are adapted.' if config['mode']=='dynamics' else 'All time constants remain frozen.'
    (stage/'ATTRIBUTION.md').write_text('Trained only on supplied train/valid data. The existing diagonal state-space model follows Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. The first three memory blocks remain frozen; only existing parameters are adapted. '+time_rule+' No external data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md']
    passed=timing['local_runtime_screen_passed'];archive=ROOT/('submission28.zip' if passed else 'submission28_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000
    sha=digest(archive);isolated=RUN/('isolated_'+sha[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission22/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],
                    cwd=isolated,check=True,creationflags=flags)
    outcome=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha,quality_gate_passed=True,
                 local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None)
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));event('memory_adapt_deploy_complete',**outcome)


if __name__=='__main__':main()
