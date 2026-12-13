"""Record a recommendation only for the exact fully verified candidate."""
from pathlib import Path
import json,hashlib,zipfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v26_dense_neural'


def main():
    outcome=json.loads((RUN/'final_outcome.json').read_text())
    assert outcome['quality_gate_passed'] and outcome['local_runtime_screen_passed']
    assert outcome['standalone_verification']['bit_exact']
    archive=Path(outcome['archive']);assert archive.resolve()==(ROOT/'submission26.zip').resolve()
    sha=hashlib.sha256(archive.read_bytes()).hexdigest();assert sha==outcome['sha256']
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;assert 'solution.py' in z.namelist()
    audit=json.loads((RUN/'audit_report.json').read_text())
    timing=json.loads((RUN/'runtime_serial.json').read_text())
    minutes=timing['conservative_callback_plus_startup_minutes']
    now=datetime.now(timezone.utc).isoformat()
    results_path=ROOT/'runs/public_results.json';results=json.loads(results_path.read_text())
    candidate=dict(version='submission26',archive=archive.name,sha256=sha,public_score=None,
                   local_audit=audit['official']['weighted_pearson'],quality_gate_passed=True,
                   local_runtime_screen_passed=True,conservative_local_minutes=minutes,archive_retained=True)
    results['unscored_candidates']['submission26']=candidate
    results['latest_candidate']=candidate
    for version,run,quality,runtime in ((25,'v25_deep_residual',False,None),(26,'v26_dense_neural',True,True),(27,'v27_forecast_filter',False,None)):
        results['latest_experiments'][f'submission{version}']=dict(quality_gate_passed=quality,
            local_runtime_screen_passed=runtime,outcome_file=f'runs/{run}/final_outcome.json')
    results['archive_note']='submission7.zip/model23 is best confirmed at0.65534; submission26.zip is the new verified local candidate with public score unknown. submission14.zip is retained as an earlier baseline.'
    results['artifact_updated_utc']=now
    results_path.write_text(json.dumps(results,indent=2)+'\n')
    readme=ROOT/'README.md';old=readme.read_text();tail='## Data'+old.split('## Data',1)[1]
    tail=tail.replace('The latest workflow is in `submission23/helpers/`.','The latest neural workflow is in `submission26/helpers/`; dense feature preparation is in `submission25/helpers/`.')
    tail=tail.replace('SUBMISSION23_WORKLOG.md','SUBMISSION25_WORKLOG.md')
    tail=tail.replace('model23 methods and verification.','model26 methods, comparisons and verification.')
    tail=tail.replace('runs/v23_shallow_residual/final_outcome.json','runs/v26_dense_neural/final_outcome.json')
    tail=tail.replace('The remaining ZIPs are submission7.zip and submission14.zip.','The cleanup retained submission7.zip and submission14.zip; the new submission26.zip was added after verification.')
    header=f'''# Alpha Connectome: ML competition by Wunder Fund

## Current submissions

Submit **[submission26.zip](submission26.zip)** as the next candidate. It keeps model23's target0 forecast and uses a compact neural readout for target1, trained with much denser coverage of scored fitting examples.

| ZIP | Purpose | Confirmed public score |
|---|---|---:|
| [submission26.zip](submission26.zip) | New verified candidate | Awaiting result |
| [submission7.zip](submission7.zip) | Best confirmed submission, model23 | 0.65534 |
| [submission14.zip](submission14.zip) | Earlier baseline | 0.65510 |

The frozen 936-sequence local audit improved from **0.680884610** to **0.681228312**, a gain of **0.000343702**. The paired 95% gain interval is **[0.000226013, 0.000453670]**. This is a modest local improvement; the new public score is unknown. Validation has been reused in prior work, and the original unmasked holdout declined slightly; details are in the [model worklog](SUBMISSION25_WORKLOG.md).

The candidate passed 80,000 independent streaming rows, sequence resets, causality, ZIP integrity and 20,000 bit-exact rows from an isolated ZIP. The conservative single-CPU local callback-plus-startup estimate is **{minutes:.2f} minutes**. Actual Linux scorer and I/O runtime remain unmeasured.

submission26.zip SHA256: `{sha}`. Size: {archive.stat().st_size:,} bytes.

'''
    readme.write_text(header+tail)
    active=f'''# Current project status

Work is complete. No training or evaluation job is running. The next candidate is **submission26.zip**, with public score unknown. The best confirmed public score remains **0.65534** for model23/submission7.zip.

## Verified artifacts

- `submission26.zip`: new candidate. SHA256 `{sha}`. Local audit 0.681228311838, gain 0.000343701970 over model23; paired 95% interval [0.000226013232, 0.000453669753].
- `submission7.zip`: confirmed public 0.65534, SHA256 `2a5733eed4a22a7586b01de827fb29c5ff158eb626ee90ea096bee44d0cc9805`.
- `submission14.zip`: earlier public 0.65510, SHA256 `5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414`.

Model26 passed 80,000 independent streaming rows, reset/causality tests, 20,000 bit-exact isolated ZIP rows and the serial one-CPU screen. Conservative local estimate: {minutes:.2f} minutes. Actual Linux runtime is unmeasured. Original unmasked holdout gain: -0.000117353422, interval [-0.000270609278, 0.000030111196]. The official masked score is the prespecified objective for this dense-population model.

## Completed research

Experiments25/26 tested broader/deeper residual forests, domain weighting, explicit cross-instrument/book interactions, denser scored fitting samples, and a compact neural head. Experiment27 tested causal forecast smoothing/extrapolation and selected the unchanged forecast. All extraction and training jobs are complete; do not restart them merely to resume work.

## Resume pointers

- [Model worklog](../SUBMISSION25_WORKLOG.md)
- [Filter experiment](../SUBMISSION27_WORKLOG.md)
- [Public results](public_results.json)
- [Final candidate](v26_dense_neural/final_outcome.json)
- [Audit report](v26_dense_neural/audit_report.json)
- [Runtime](v26_dense_neural/runtime_serial.json)
- [Frozen selection](v26_dense_neural/frozen_selection.json)

Helpers are in `submission26/helpers/`. Dense fitting caches remain in `runs/v25_deep_residual/dense_fit/`; comparison models and full forecast caches remain in the matching runs directories. Historical validation reuse limits generalization claims. Await a user-reported public score for this exact archive before updating the confirmed best.
'''
    (ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text(active)
    worklog=ROOT/'SUBMISSION25_WORKLOG.md';body=worklog.read_text()
    body=body.replace('# Stronger residual forests, 2026-10-24','# Dense neural readout and model comparisons, 2026-10-24',1)
    body+=f'''\n\nFinal artifact verified {now}: `submission26.zip`, {archive.stat().st_size} bytes, SHA256 `{sha}`. It passed 80,000 independent Torch/ORT streaming rows, reset/causality and 20,000 bit-exact isolated ZIP rows. Conservative serial one-CPU estimate: {minutes:.6f} minutes, passing the 58.5-minute screen. Public score unknown. The last runtime change inlines the neural callback with contract/reassociation arithmetic flags; trained weights are unchanged and all affected streaming/isolation checks were repeated. Initial conservative timing 58.777875 minutes missed the buffer; its result is retained in `runtime_before_inlining.json`.\n
Reproduce the final model using the retained dense cache:\n
```powershell
venv/Scripts/python.exe submission25/helpers/dense_scored.py
venv/Scripts/python.exe submission26/helpers/train.py
venv/Scripts/python.exe submission26/helpers/evaluate.py
venv/Scripts/python.exe submission26/helpers/evaluate.py --audit
venv/Scripts/python.exe submission26/helpers/deploy.py
venv/Scripts/python.exe submission26/helpers/deploy.py --finish
venv/Scripts/python.exe submission26/helpers/report.py
```\n'''
    worklog.write_text(body)
    filterlog=ROOT/'SUBMISSION27_WORKLOG.md';body=filterlog.read_text()
    body=body.replace('Status: generating selection forecast streams. Results are in `runs/v27_forecast_filter/`.','Status: complete. Both targets selected mix0, reproducing the exact parent. No audit or ZIP was produced. Results remain in `runs/v27_forecast_filter/`.')
    filterlog.write_text(body)
    experimental=ROOT/'submission26_experimental.zip'
    if experimental.exists() and hashlib.sha256(experimental.read_bytes()).hexdigest()=='723b7a3f410e9fbe7286f6f4d7e26401602d09fa9b837c3a48153e5b45980a0e':
        experimental.unlink()
    outcome['recommended_archive']=str(archive);outcome['recorded_utc']=now
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2))
    print(json.dumps(candidate))


if __name__=='__main__':main()
