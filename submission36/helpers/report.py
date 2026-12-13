"""Publish local results only for the fully verified exact final archive."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v36_target0_reuse'


def main():
    outcome=json.loads((RUN/'final_outcome.json').read_text());audit=json.loads((RUN/'audit_report.json').read_text());config=json.loads((RUN/'frozen_selection.json').read_text())
    timing=json.loads((RUN/'runtime_serial.json').read_text());holdout=json.loads((RUN/'original_holdout_report.json').read_text())
    assert outcome['quality_gate_passed'] and outcome['local_runtime_screen_passed'] and outcome['standalone_verification']['bit_exact']
    archive=Path(outcome['archive']);assert archive.resolve()==(ROOT/'submission36.zip').resolve();sha=hashlib.sha256(archive.read_bytes()).hexdigest();assert sha==outcome['sha256']
    assert hashlib.sha256((ROOT/'submission26.zip').read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and 'solution.py' in z.namelist()
    minutes=timing['conservative_callback_plus_startup_minutes'];new=audit['official']['weighted_pearson'];old=audit['public26']['weighted_pearson'];gain=audit['gain_vs_public26'][0]
    low=audit['paired_intervals95'][0][1][0];high=audit['paired_intervals95'][1][1][0]
    every20_old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())['every20']['weighted_pearson'];every20_new=every20_old+audit['gain_vs_public26'][1]
    candidate=dict(version='submission36',archive=archive.name,sha256=sha,public_score=None,local_audit=new,quality_gate_passed=True,
        local_runtime_screen_passed=True,conservative_local_minutes=minutes,archive_retained=True)
    path=ROOT/'runs/public_results.json';results=json.loads(path.read_text());results['unscored_candidates']['submission36']=candidate;results['latest_candidate']=candidate
    for version,run in ((28,'v28_memory_adapt'),(29,'v29_cnn_adapt'),(30,'v30_broad_target0'),(31,'v31_hidden_cross'),(32,'v32_regularized_hidden'),(33,'v33_cnn_state_readout'),(34,'v34_target1_specialist'),(35,'v35_full64'),(36,'v36_target0_reuse')):
        results['latest_experiments'][f'submission{version}']=dict(quality_gate_passed=version in (35,36),local_runtime_screen_passed=True if version==36 else None,outcome_file=f'runs/{run}/final_outcome.json')
    results['archive_note']='submission26.zip is best confirmed at 0.65548. submission36.zip is the verified local candidate, public score unknown. Parent35 was superseded before ZIP packaging. All scored archives are preserved.'
    results['artifact_updated_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(results,indent=2)+'\n')
    (ROOT/'runs/v35_full64/final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=True,archive=None,
        independent_streaming_rows=80000,local_runtime_screen_passed=None,superseded_by='submission36',reason='Both-target correction adds a further independently checked audit gain; package the stronger candidate only'),indent=2))
    readme=ROOT/'README.md';tail='## Data'+readme.read_text().split('## Data',1)[1]
    tail=tail.replace('The latest neural workflow is in `submission26/helpers/`; dense feature preparation is in `submission25/helpers/`.','The latest wider-head training is in `submission35/helpers/`; final correction selection and deployment are in `submission36/helpers/`.')
    tail=tail.replace('[Current worklog](SUBMISSION25_WORKLOG.md): model26 methods, comparisons and verification.','[Current worklog](SUBMISSION36_WORKLOG.md): final corrections, comparisons and verification; wider-head training is in [experiment35](SUBMISSION35_WORKLOG.md).')
    tail=tail.replace('runs/v26_dense_neural/final_outcome.json','runs/v36_target0_reuse/final_outcome.json')
    header=f'''# Alpha Connectome: ML competition by Wunder Fund

## Current submissions

Use **[submission36.zip](submission36.zip)** as the next candidate. A 64-unit readout retains all 922 inputs and corrects both targets; backbone weights are unchanged. Verified float32 activation approximations recover runtime budget. Its public score is unknown.

| ZIP | Purpose | Confirmed public score |
|---|---|---:|
| [submission36.zip](submission36.zip) | New verified local candidate | Awaiting result |
| [submission26.zip](submission26.zip) | Best confirmed submission | 0.65548 |
| [submission7.zip](submission7.zip) | Previous model23 | 0.65534 |
| [submission14.zip](submission14.zip) | Earlier baseline | 0.65510 |

| Local population | Model26 | Model36 | Gain |
|---|---:|---:|---:|
| Official masked audit, 936 sequences | {old:.9f} | {new:.9f} | {gain:+.9f} |
| Every 20 rows diagnostic | {every20_old:.9f} | {every20_new:.9f} | {audit['gain_vs_public26'][1]:+.9f} |
| Original unmasked holdout, 1,061 sequences | {holdout['public26']['weighted_pearson']:.9f} | {holdout['candidate']['weighted_pearson']:.9f} | {holdout['gain']:+.9f} |

The paired 95% official gain interval is **[{low:.9f}, {high:.9f}]**. Historical validation reuse and inherited original-holdout exposure limit generalization claims. The public improvement remains unverified; see the [worklog](SUBMISSION36_WORKLOG.md).

The candidate passed 80,000 independent streaming rows, sequence reset and causality, ZIP CRC, and 20,000 bit-exact rows from an isolated ZIP. Conservative local callback-plus-startup runtime is **{minutes:.2f} minutes** on one CPU. Actual Linux scorer and I/O runtime remain unmeasured.

submission36.zip SHA256: `{sha}`. Size: {archive.stat().st_size:,} bytes. All scored archives are preserved.

''';readme.write_text(header+tail)
    active=f'''# Current project status

Work is complete. Next candidate: **submission36.zip**, public score unknown. Best confirmed remains **submission26.zip at 0.65548**. All scored archives and experiment checkpoints are preserved.

Model36 uses parent35 `{config['parent']['name']}`, neural target1 blend {config['parent']['blend']}; target0 old-correction weight {config['old_weight']} and neural blend {config['neural_blend']}. The 64-unit head keeps all 922 inputs. Original backbone weights remain unchanged; float32 activation approximations are separately verified.

Official 936-sequence audit: {old:.12f} to {new:.12f}, gain {gain:.12f}, paired 95% interval [{low:.12f}, {high:.12f}]. Additional gain over parent35: {audit['gain_vs_parent35'][0]:.12f}, with positive paired interval. Every-20-row gain {audit['gain_vs_public26'][1]:.12f}. Original unmasked holdout gain {holdout['gain']:.12f}, interval {holdout['paired_interval95']}.

The archive passed 80,000 independent streaming rows, reset and causality,20,000bit-exact isolated ZIP rows and serial runtime ({minutes:.4f} minutes conservative local estimate). Actual Linux runtime and public improvement remain unverified. SHA256 `{sha}`.

Experiments28,29,33,34 failed selection;30 failed audit;31,32 had positive audit means but intervals including zero. Parent35 passed the audit and 80k streaming checks, then was superseded before ZIP packaging by36. No training or evaluation job remains running; do not repeat completed extraction.

- [Final worklog](../SUBMISSION36_WORKLOG.md)
- [Wider-head training](../SUBMISSION35_WORKLOG.md)
- [Outcome](v36_target0_reuse/final_outcome.json)
- [Audit](v36_target0_reuse/audit_report.json)
- [Runtime](v36_target0_reuse/runtime_serial.json)
- [Public scores](public_results.json)

Historical validation reuse and inherited original-holdout exposure remain limitations. Await a user-reported score for this exact archive before updating the confirmed best.
''';(ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text(active)
    worklog=ROOT/'SUBMISSION36_WORKLOG.md';text=worklog.read_text().split('\n## Final verified result\n')[0]
    text+=f'''\n## Final verified result

Selected target0 old weight {config['old_weight']}, neural blend {config['neural_blend']}, retaining the exact parent35 target1 correction. Official audit {old:.12f} to {new:.12f}, gain {gain:.12f}, paired 95% interval [{low:.12f}, {high:.12f}]. Additional mean gain over35 was {audit['gain_vs_parent35'][0]:.12f}. Every-20-row gain {audit['gain_vs_public26'][1]:.12f}. Original unmasked holdout gain {holdout['gain']:.12f}, interval {holdout['paired_interval95']}.

Deployment passed 80,000 independent full-context Torch/ORT streaming rows, resets, future-suffix causality,20,000bit-exact isolated ZIP rows, Python3.11 syntax and ZIP CRC. Fast activation approximations are included in these checks. Conservative local runtime {minutes:.4f} minutes; actual Linux runtime and public improvement remain unmeasured.

Archive: `submission36.zip`, {archive.stat().st_size:,} bytes, SHA256 `{sha}`. Parent35 was superseded before ZIP packaging. Best confirmed26 and all scored archives remain preserved. Full results are in `runs/v36_target0_reuse/`.
''';worklog.write_text(text)
    print(json.dumps(dict(archive=str(archive),sha256=sha,audit_gain=gain,conservative_minutes=minutes,public_score=None)),flush=True)


if __name__=='__main__':main()
