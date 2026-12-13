"""Verify the compact student and enforce the one-CPU runtime budget."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission20.helpers.core import *
from submission20.helpers.bundle import export,load
import submission16.helpers.deploy as reference_deploy
from threadpoolctl import threadpool_limits
import subprocess,zipfile


class Reference:
    def __init__(self,state,blend):
        self.state=state;self.blend=blend;self.mean=torch.from_numpy(state['mean']);self.std=torch.from_numpy(state['std'])
    def __call__(self,features,experts,base):return torch.from_numpy(apply(features.numpy(),base.numpy(),self.state,self.blend))


def main():
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text());p=RUN/'audit_report.json';report=json.loads(p.read_text()) if p.exists() else None
    if not report or not report['quality_gate_passed']:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='Student did not pass frozen quality checks'),indent=2));event('distilled_not_deployed');return
    state=candidates()[config['name']];stage=ROOT/'submission20';files,optimization=export(state,config,stage)
    reference_deploy.event=event;reference_deploy.load=load;reference_deploy.apply=lambda raw,base,cfg:raw
    checked,x,expected=reference_deploy.verify(Reference(state,config['blend']),config,stage);checked['student_reference']='NumPy linear readout with independent frozen Torch/ORT backbones'
    inputs=RUN/'isolation_inputs.npz';np.savez(inputs,x=x,expected=expected);flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timing_path=RUN/'runtime_serial.json'
    event('distilled_serial_runtime_started')
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text());passed=timing['local_runtime_screen_passed'];checked['runtime']=timing;(stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission20',architecture='Single joint GRU/CNN/spectral model15;457parameter distilled context correction for t1 and learned monotone forecast calibration for t0',selection=config,validation=report,runtime=timing,
        training=json.loads((RUN/'training_complete.json').read_text()),calibration_training=json.loads((ROOT/'runs/v18_monotonic/training_complete.json').read_text()),optimization=optimization,
        inference='No additional backbone and no conditional MLP; one scalar456feature reduction',known_public_best=dict(version='submission14',score=.65510),public_score=None,requested_public_score=.67,requested_score_verified=False,
        scoring_mask_is_input=False,external_market_data_or_weights=False,runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'ATTRIBUTION.md').write_text('Independent GRU/CNN, conditional teacher and linear student implementation, trained only on supplied train/valid data. Diagonal spectral memory concept: Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Weighted monotonic fit uses scipy.optimize.isotonic_regression; submitted interpolation is independent. No external market data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md'];archive=ROOT/('submission20.zip' if passed else 'submission20_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None,requested_score_verified=False)
    (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('distilled_deploy_complete',**result)


if __name__=='__main__':main()
