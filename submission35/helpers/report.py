"""Record the exact specialist only after quality, runtime and ZIP checks."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v35_full64'


def main():
    outcome=json.loads((RUN/'final_outcome.json').read_text());audit=json.loads((RUN/'audit_report.json').read_text());config=json.loads((RUN/'frozen_selection.json').read_text())
    timing=json.loads((RUN/'runtime_serial.json').read_text());holdout=json.loads((RUN/'original_holdout_report.json').read_text())
    assert outcome['quality_gate_passed'] and outcome['local_runtime_screen_passed'] and outcome['standalone_verification']['bit_exact']
    archive=Path(outcome['archive']);assert archive.resolve()==(ROOT/'submission35.zip').resolve()
    sha=hashlib.sha256(archive.read_bytes()).hexdigest();assert sha==outcome['sha256']
    assert hashlib.sha256((ROOT/'submission26.zip').read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and 'solution.py' in z.namelist()
    minutes=timing['conservative_callback_plus_startup_minutes'];new=audit['official']['weighted_pearson'];old=audit['public26']['weighted_pearson'];gain=audit['gain_vs_public26'][0]
    low=audit['paired_bootstrap_interval95'][0][0];high=audit['paired_bootstrap_interval95'][1][0]
    candidate=dict(version='submission35',archive=archive.name,sha256=sha,public_score=None,local_audit=new,
        quality_gate_passed=True,local_runtime_screen_passed=True,conservative_local_minutes=minutes,archive_retained=True)
    path=ROOT/'runs/public_results.json';results=json.loads(path.read_text());results['unscored_candidates']['submission35']=candidate;results['latest_candidate']=candidate
    for version,run in ((28,'v28_memory_adapt'),(29,'v29_cnn_adapt'),(30,'v30_broad_target0'),(31,'v31_hidden_cross'),(32,'v32_regularized_hidden'),(33,'v33_cnn_state_readout'),(34,'v34_target1_specialist'),(35,'v35_full64')):
        results['latest_experiments'][f'submission{version}']=dict(quality_gate_passed=version==35,local_runtime_screen_passed=True if version==35 else None,outcome_file=f'runs/{run}/final_outcome.json')
    results['archive_note']='submission26.zip remains best confirmed at0.65548. submission35.zip is a verified local candidate with public score unknown. All scored archives are preserved.'
    results['artifact_updated_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(results,indent=2)+'\n')
    description=f"The wider readout has64neurons and all922inputs, using the selected {config['mode']} training control. Backbone and target0 weights are retained. Separately verified float32 activation approximations recover runtime budget."
    readme=ROOT/'README.md';tail='## Data'+readme.read_text().split('## Data',1)[1]
    tail=tail.replace('The latest neural workflow is in `submission26/helpers/`; dense feature preparation is in `submission25/helpers/`.','The latest specialist workflow is in `submission35/helpers/`; dense fitting inputs remain in `runs/v25_deep_residual/dense_fit/`.')
    tail=tail.replace('[Current worklog](SUBMISSION25_WORKLOG.md): model26 methods, comparisons and verification.','[Current worklog](SUBMISSION35_WORKLOG.md): target1 specialists, comparisons and verification.')
    tail=tail.replace('runs/v26_dense_neural/final_outcome.json','runs/v35_full64/final_outcome.json')
    header=f'''# Alpha Connectome: ML competition by Wunder Fund

## Current submissions

Use **[submission35.zip](submission35.zip)** as the next candidate. {description} Its public score is unknown.

| ZIP | Purpose | Confirmed public score |
|---|---|---:|
| [submission35.zip](submission35.zip) | New verified local candidate | Awaiting result |
| [submission26.zip](submission26.zip) | Best confirmed submission | 0.65548 |
| [submission7.zip](submission7.zip) | Previous model23 | 0.65534 |
| [submission14.zip](submission14.zip) | Earlier baseline | 0.65510 |

The frozen 936-sequence local audit improved from **{old:.9f}** to **{new:.9f}**, gain **{gain:.9f}**, with paired 95% interval **[{low:.9f}, {high:.9f}]**. The original unmasked holdout gain was **{holdout['gain']:.9f}**. Historical validation reuse and inherited original-holdout label exposure limit generalization claims. Details are in the [worklog](SUBMISSION35_WORKLOG.md).

The candidate passed 80,000 independent streaming rows, reset and causality checks, ZIP integrity, and 20,000 bit-exact rows from an isolated ZIP. Conservative local runtime is **{minutes:.2f} minutes** on one CPU; actual Linux scorer and I/O runtime remain unmeasured.

submission35.zip SHA256: `{sha}`. Size: {archive.stat().st_size:,} bytes. All scored archives are preserved.

''';readme.write_text(header+tail)
    active=f'''# Current project status

Experiment35 is complete. Next candidate: **submission35.zip**, public score unknown. Best confirmed: **submission26.zip at0.65548**. All scored archives and completed experiment checkpoints remain preserved.

Selected `{config['name']}` at blend {config['blend']}. {description} Selection gain {config['selection_gain_vs_public26']:.12f}. Audit {old:.12f} to {new:.12f}; gain {gain:.12f}, paired95% interval [{low:.12f}, {high:.12f}]. Every-20-row gain {audit['gain_vs_public26'][1]:.12f}. Original unmasked holdout gain {holdout['gain']:.12f}, interval {holdout['paired_interval95']}.

The archive passed 80,000 independent Torch/ORT streaming rows, reset and causality,20,000 bit-exact isolated ZIP rows, and serial one-CPU runtime ({minutes:.4f}minutes conservative local estimate). Actual Linux runtime and public improvement remain unverified. Candidate SHA256 `{sha}`.

Experiments28,29,33,34 failed selection;30 failed audit;31,32 had positive audit means but confidence intervals including zero. None was packaged. No training or evaluation job remains running. Do not restart completed extraction merely to resume work.

- [Worklog](../SUBMISSION35_WORKLOG.md)
- [Outcome](v35_full64/final_outcome.json)
- [Audit](v35_full64/audit_report.json)
- [Runtime](v35_full64/runtime_serial.json)
- [Public results](public_results.json)

Historical validation reuse and inherited original-holdout exposure remain limitations. Await a user-reported public score for this exact archive before updating the confirmed best.
''';(ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text(active)
    worklog=ROOT/'SUBMISSION35_WORKLOG.md';text=worklog.read_text().split('\n## Final verified result\n')[0]
    text+=f'''\n## Final verified result

Selected `{config['name']}`, blend {config['blend']}; selection gain {config['selection_gain_vs_public26']:.12f}. Audit {old:.12f} to {new:.12f}, gain {gain:.12f}, paired95% interval [{low:.12f}, {high:.12f}]. Every-20-row gain {audit['gain_vs_public26'][1]:.12f}. Original unmasked holdout gain {holdout['gain']:.12f}, interval {holdout['paired_interval95']}.

{description} All deployment checks passed:80,000 independent streaming rows, reset and causality,20,000 bit-exact isolated ZIP rows, Python3.11 syntax, ZIP CRC, and the serial runtime screen ({minutes:.4f}minutes conservative local estimate). Actual Linux runtime and public improvement remain unverified.

Archive `submission35.zip`, {archive.stat().st_size:,}bytes, SHA256 `{sha}`. Best confirmed26 and all scored archives are retained. Structured results are in `runs/v35_full64/`.
''';worklog.write_text(text)
    print(json.dumps(dict(archive=str(archive),sha256=sha,audit_gain=gain,conservative_minutes=minutes,public_score=None)),flush=True)


if __name__=='__main__':main()
