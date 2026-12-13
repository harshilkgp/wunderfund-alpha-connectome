"""Fold the selected readout into the original fast head; runtime unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission17.helpers.core import *
from submission15.helpers.bundle import export
import submission15.helpers.deploy as reference_deploy
from threadpoolctl import threadpool_limits
import subprocess,zipfile


def check_fold(state,config,head):
    coef=decoded_candidate(state);old=parent_head();cache=np.load(ROOT/'runs/v14_fast_head/train_cache/x.npy',mmap_mode='r');errors=[]
    for a in (0,160000,320000,600000):
        f=np.array(cache[a:a+512]);_,mixed,delta=fast_features(old,f);basis=np.column_stack((mixed,delta)).astype(np.float32)
        expected=delta+np.asarray(config['blends'],np.float32)*(basis@coef[:,:18].T+coef[:,18])
        with torch.no_grad():actual=head(torch.from_numpy(f),torch.zeros(len(f),2)).numpy()
        error=float(abs(actual-expected).max());assert error<2e-5,error;errors.append(error)
    return dict(fit_only_rows=2048,max_fold_error=max(errors),inference_architecture_unchanged_from15=True)


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());p=RUN/'audit_report.json';report=json.loads(p.read_text()) if p.exists() else None
    if not report or not report['quality_gate_passed']:
        result=dict(quality_gate_passed=False,reason='Full-metric readout did not pass the frozen quality checks; retain current archive',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('metric_readout_not_deployed',**result);return
    state=candidates()[config['name']];head=folded_head(state['coef'],config['blends'],state['mean'],state['std']);head.eval();fold=check_fold(state,config,head)
    stage=ROOT/'submission17';files=export(head,PARENT,stage);reference_deploy.event=event
    checked,x,expected=reference_deploy.verify(head,PARENT,stage);checked['folding']=fold
    inputs=RUN/'isolation_inputs.npz';np.savez(inputs,x=x,expected=expected);flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timing_path=RUN/'runtime_serial.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text());passed=timing['local_runtime_screen_passed'];checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission17',architecture='Same single-GRU/CNN/spectral architecture as15;38parameter full-global-metric refit folded into existing final readout',selection=config,validation=report,runtime=timing,
                  training=json.loads((RUN/'training_complete.json').read_text()),known_public_best=dict(version='submission14',score=.65510),public_score=None,requested_public_score=.67,requested_score_verified=False,
                  scoring_mask_is_input=False,external_market_data_or_weights=False,runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'ATTRIBUTION.md').write_text('Independently implemented GRU/CNN training and metric-aligned readout. Spectral memory concept: Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. All training uses supplied train/valid data only; no external market data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md'];archive=ROOT/('submission17.zip' if passed else 'submission17_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission15/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None,requested_score_verified=False)
    (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('metric_readout_deploy_complete',**result)


if __name__=='__main__':main()
