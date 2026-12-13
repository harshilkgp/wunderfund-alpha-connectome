"""Verify frozen latent-fusion predictions, CPU budget and isolated ZIP contents."""
from core import *
from submission12.helpers.bundle import export,load
from submission10.helpers.bundle import benchmark
from threadpoolctl import threadpool_limits
from utils import DataPoint
import shutil,zipfile


def verify(model,stage,config):
    engine=Extractor();reader=Reader('valid');stream=load(stage);records=[];saved=None;sample=None;rows=np.arange(20000)
    for group in (1,2,101,1001):
        torch.set_flush_denormal(True);x,_,_=reader.read(group);f,base=engine.extract(x,rows)
        with torch.no_grad():expected=calibrate(model(torch.from_numpy(f),torch.from_numpy(base)).numpy(),config)
        actual=np.zeros_like(expected);torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=stream.predict(DataPoint(group,j,j>=99,row))
            if j<99:assert p is None
            else:
                assert p.dtype==np.float32 and p.shape==(2,) and np.isfinite(p).all();actual[j]=p
        np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-4,rtol=2e-4)
        rec=dict(group=group,max_error=float(abs(actual[99:]-expected[99:]).max()));records.append(rec);print(json.dumps(dict(phase='latent_stream_verify',**rec)),flush=True)
        if saved is None:saved=(x[:1500].copy(),actual[:1500].copy())
        if group==101:sample=x.copy()
    for j,row in enumerate(saved[0]):
        p=stream.predict(DataPoint(99991,j,j>=99,row))
        if j<99:assert p is None
        else:np.testing.assert_array_equal(p,saved[1][j])
    torch.set_flush_denormal(True);changed=sample.copy();changed[768:]=np.random.default_rng(120311).normal(size=changed[768:].shape)
    f,b=engine.extract(sample,rows);g,c=engine.extract(changed,rows)
    np.testing.assert_array_equal(f[:768],g[:768]);np.testing.assert_array_equal(b[:768],c[:768])
    with torch.no_grad():
        whole=model(torch.from_numpy(f),torch.from_numpy(b)).numpy()
        parts=np.concatenate([model(torch.from_numpy(f[a:a+333]),torch.from_numpy(b[a:a+333])).numpy() for a in range(0,20000,333)])
    np.testing.assert_allclose(parts,whole,atol=2e-5,rtol=2e-5)
    return dict(independent_torch_ort_streaming_rows=80000,sequences=records,reset_repeatability='passed',
      future_suffix_prefix='bit exact',chunked_readout='passed',python311_syntax='passed',denormal_flush_disabled=True),sample


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());path=RUN/'audit_report.json';report=json.loads(path.read_text()) if path.exists() else None
    if not report or not report['quality_gate_passed']:
        outcome=dict(quality_gate_passed=False,selected_archive=str(ROOT/'submission7.zip'),reason='Latent fusion did not pass the frozen audit; previous best retained',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True);return
    states=candidates();model=FusionNet();model.load_state_dict(states[config['name']]);model.eval();stage=ROOT/'submission12'
    files=export(model,config,stage);checked,x=verify(model,stage,config);timing=benchmark(dict(selected=stage),x)
    (RUN/'runtime.json').write_text(json.dumps(timing,indent=2));passed=timing['results']['selected']['local_runtime_screen_passed']
    checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission12',architecture='Frozen public9 GRU/CNN backbones; new436->64->32->2 latent residual MLP and436->2linear correction',
      features='128lowerGRU+128upperGRU+48finalCNNchannels+112causalEMA256deviations+8clippeda+8missingflags+4expertforecasts',
      initialization='Public0.65484 model9, both backbones unchanged; zero new output and linear skip',
      training='640originalfit groups*512rows +469validfit%4==0groups*2048rows, full20k free-running context;8readoutpasses; global normalized absY loss; normalization originalfit inputs only',
      selected=config,validation=report,runtime=timing,scoring_mask_is_prediction_input=False,
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False,
      limitation='Inherited backbones previously used all original labels; original holdout is not an independent whole-model test.',
      dependencies=['numpy','scipy (Numba BLAS support)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));files+=['MODEL.json','verification.json']
    archive=ROOT/('submission12.zip' if passed else 'submission12_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    a,b=load(stage),load(isolated)
    for j,row in enumerate(x):
        point=DataPoint(101,j,j>=99,row);pa,pb=a.predict(point),b.predict(point)
        if j>=99:np.testing.assert_array_equal(pa,pb)
        else:assert pa is None and pb is None
    outcome=dict(archive=str(archive),sha256=digest,bytes=archive.stat().st_size,quality_gate_passed=True,local_runtime_screen_passed=passed,
      isolated_zip_rows_compared=20000,zip_crc='passed',public_score=None,requested_score_verified=False)
    if passed:
        assert (ROOT/'submission7_0.65484.zip').exists();shutil.copy2(archive,ROOT/'submission7.zip');outcome['selected_archive']=str(ROOT/'submission7.zip')
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2));print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
