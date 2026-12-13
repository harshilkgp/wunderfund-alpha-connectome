"""Export flat native16 with a tiny t0 calibration, then verify and time serially."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission19.helpers.core import *
from submission16.helpers.core import ConditionalHead,candidates as conditional_candidates,torch
from submission18.helpers.core import candidates as curves,apply as calibrate_predictions
from submission16.helpers.bundle import export,arrays
import submission16.helpers.deploy as reference_deploy
from submission16.helpers.evaluate import apply as conditional_apply
from submission19.helpers.vectorize import optimize
from threadpoolctl import threadpool_limits
import subprocess,zipfile


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config,report=freeze_and_audit()
    if not report['quality_gate_passed']:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='Complementary corrections failed quality check'),indent=2));return
    conditional=config['conditional'];calibration=config['calibration'];curve=curves()[calibration['name']]
    head=ConditionalHead();head.load_state_dict(conditional_candidates()[conditional['name']]);head.eval();stage=ROOT/'submission19';files=export(head,conditional,stage)
    values=arrays(head,conditional);values.update(map_x=curve['x'],map_y=curve['y'],map_blend=np.asarray(calibration['blends'],np.float32));np.savez_compressed(stage/'conditional_weights.npz',**values)
    extra,vectorization=optimize(stage);files+=extra
    reference_deploy.event=event
    def reference_apply(raw,base,cfg):return calibrate_predictions(conditional_apply(raw,base,cfg),curve,calibration['blends'])
    reference_deploy.apply=reference_apply
    checked,x,expected=reference_deploy.verify(head,conditional,stage)
    inputs=RUN/'isolation_inputs.npz';np.savez(inputs,x=x,expected=expected);flags=getattr(subprocess,'CREATE_NO_WINDOW',0);timing_path=RUN/'runtime_serial.json'
    event('complementary_serial_runtime_started')
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/benchmark_isolated.py'),str(stage),str(ROOT),str(inputs),str(timing_path)],check=True,creationflags=flags)
    timing=json.loads(timing_path.read_text());passed=timing['local_runtime_screen_passed'];checked['runtime']=timing
    (stage/'verification.json').write_text(json.dumps(checked,indent=2))
    metadata=dict(candidate='submission19',architecture='Single jointly trained GRU/CNN plus spectral/current model15; conditional context correction for t1 and learned monotone forecast link for t0',selection=config,validation=report,runtime=timing,
        training=dict(conditional=json.loads((ROOT/'runs/v16_conditional/training_complete.json').read_text()),calibration=json.loads((ROOT/'runs/v18_monotonic/training_complete.json').read_text())),
        optimization=dict(flat_native_state=True,input_normalization_folded_into_first_matrix_with_equivalent_raw_feature_clipping=True,zero_blend_t0_conditional_outputs_omitted=True,extra_backbone=False,compiled_row_products=vectorization),
        known_public_best=dict(version='submission14',score=.65510),public_score=None,requested_public_score=.67,requested_score_verified=False,scoring_mask_is_input=False,external_market_data_or_weights=False,
        runtime_dependencies=['numpy','scipy (Numba BLAS)','numba','threadpoolctl'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'ATTRIBUTION.md').write_text('Independent GRU/CNN and conditional expert implementation. Spectral memory concept: Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Monotonic calibration is fitted with scipy.optimize.isotonic_regression (PAVA) using supplied training labels only. No external market data or weights.\n')
    files+=['MODEL.json','verification.json','ATTRIBUTION.md'];archive=ROOT/('submission19.zip' if passed else 'submission19_experimental.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(stage/name,name)
    assert archive.stat().st_size<20_000_000;digest=hashlib.sha256(archive.read_bytes()).hexdigest();isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;z.extractall(isolated)
    isolation=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(ROOT/'submission16/helpers/verify_isolated.py'),str(isolated),str(inputs),str(isolation)],cwd=isolated,check=True,creationflags=flags)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,quality_gate_passed=True,local_runtime_screen_passed=passed,standalone_verification=json.loads(isolation.read_text()),zip_crc='passed',public_score=None,requested_score_verified=False)
    (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('complementary_deploy_complete',**result)


if __name__=='__main__':main()
