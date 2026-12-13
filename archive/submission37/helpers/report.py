"""Record the exact verified archive and keep the public best unchanged."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v37_lookup_runtime'


def main():
    outcome=json.loads((RUN/'final_outcome.json').read_text());audit=json.loads((RUN/'audit_report.json').read_text());config=json.loads((RUN/'frozen_selection.json').read_text())
    timing=json.loads((RUN/'runtime_compare.json').read_text());holdout=json.loads((RUN/'original_holdout_report.json').read_text())
    assert outcome['quality_gate_passed'] and outcome['local_runtime_screen_passed'] and outcome['standalone_verification']['bit_exact']
    archive=Path(outcome['archive']);assert archive.resolve()==(ROOT/'submission37.zip').resolve();sha=hashlib.sha256(archive.read_bytes()).hexdigest();assert sha==outcome['sha256']
    assert hashlib.sha256((ROOT/'submission26.zip').read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and 'solution.py' in z.namelist()
    minutes=timing['control_normalized_minutes'];new=audit['official']['weighted_pearson'];old=audit['public26']['weighted_pearson'];gain=audit['gain_vs_public26'][0]
    low=audit['paired_intervals95'][0][1][0];high=audit['paired_intervals95'][1][1][0]
    every20_old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())['every20']['weighted_pearson'];every20_new=every20_old+audit['gain_vs_public26'][1]
    candidate=dict(version='submission37',archive=archive.name,sha256=sha,public_score=None,local_audit_reference=new,
        learned_model='submission36, same learned coefficients with zero padding',quality_gate_passed=True,local_runtime_screen_passed=True,
        runtime_screen_kind='Matched confirmed26 control, actual Linux runtime unmeasured',control_normalized_minutes=minutes,archive_retained=True)
    path=ROOT/'runs/public_results.json';results=json.loads(path.read_text());results['unscored_candidates']['submission37']=candidate;results['latest_candidate']=candidate
    for version,run in ((28,'v28_memory_adapt'),(29,'v29_cnn_adapt'),(30,'v30_broad_target0'),(31,'v31_hidden_cross'),(32,'v32_regularized_hidden'),(33,'v33_cnn_state_readout'),(34,'v34_target1_specialist'),(35,'v35_full64'),(36,'v36_target0_reuse'),(37,'v37_lookup_runtime')):
        results['latest_experiments'][f'submission{version}']=dict(quality_gate_passed=version>=35,local_runtime_screen_passed=True if version==37 else False if version==36 else None,outcome_file=f'runs/{run}/final_outcome.json')
    results['archive_note']='submission26.zip remains best confirmed at0.65548. submission37.zip is the verified local candidate, public score unknown. The failed-runtime submission36_experimental.zip is retained for research. All scored archives remain unchanged.'
    results['artifact_updated_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(results,indent=2)+'\n')
    (ROOT/'runs/v35_full64/final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=True,archive=None,superseded_by='submission37',reason='Both-target correction and faster runtime produced the stronger final candidate'),indent=2))
    oldpath=ROOT/'runs/v36_target0_reuse/final_outcome.json';d=json.loads(oldpath.read_text());d['superseded_by']='submission37';oldpath.write_text(json.dumps(d,indent=2))
    readme=ROOT/'README.md';tail='## Data'+readme.read_text().split('## Data',1)[1]
    tail=tail.replace('The latest neural workflow is in `submission26/helpers/`; dense feature preparation is in `submission25/helpers/`.','Wider-head training is in `submission35/helpers/`, correction selection in `submission36/helpers/`, and final runtime/deployment in `submission37/helpers/`.')
    tail=tail.replace('[Current worklog](SUBMISSION25_WORKLOG.md): model26 methods, comparisons and verification.','[Current worklog](SUBMISSION37_WORKLOG.md): final runtime and verification; see [model35](SUBMISSION35_WORKLOG.md) and [model36](SUBMISSION36_WORKLOG.md) for training and correction selection.')
    tail=tail.replace('runs/v26_dense_neural/final_outcome.json','runs/v37_lookup_runtime/final_outcome.json')
    header=f'''# Alpha Connectome: ML competition by Wunder Fund

## Current submissions

Use **[submission37.zip](submission37.zip)** as the next candidate. The wider neural head corrects both targets, keeping all 922 learned inputs and the original backbone weights. Cubic activation lookups and a row-major projection recover runtime budget. Its public score is unknown.

| ZIP | Purpose | Confirmed public score |
|---|---|---:|
| [submission37.zip](submission37.zip) | New verified candidate | Awaiting result |
| [submission26.zip](submission26.zip) | Best confirmed submission | 0.65548 |
| [submission7.zip](submission7.zip) | Previous model23 | 0.65534 |
| [submission14.zip](submission14.zip) | Earlier baseline | 0.65510 |

| Reference population | Model26 | New learned model | Gain |
|---|---:|---:|---:|
| Official masked audit, 936 sequences | {old:.9f} | {new:.9f} | {gain:+.9f} |
| Every 20 rows diagnostic | {every20_old:.9f} | {every20_new:.9f} | {audit['gain_vs_public26'][1]:+.9f} |
| Original unmasked holdout, 1,061 sequences | {holdout['public26']['weighted_pearson']:.9f} | {holdout['candidate']['weighted_pearson']:.9f} | {holdout['gain']:+.9f} |

The paired 95% official gain interval is **[{low:.9f}, {high:.9f}]**. These are full-precision reference-model scores; the deployed approximation passed 80,000 independent streaming rows with negligible metric differences. Historical validation reuse and inherited original-holdout exposure limit generalization claims. The unmasked holdout decline is a material tradeoff. Public improvement remains unverified.

The candidate passed resets, causality, Python3.11 syntax, ZIP CRC and 20,000 bit-exact rows from an isolated ZIP. Conservative **control-normalized runtime is {minutes:.2f} minutes**. Raw timing on the currently degraded host is {timing['raw_current_host_minutes']:.2f} minutes, and the confirmed baseline is also much slower than its historical timing. The new candidate was no slower than that baseline in matched measurements. Actual Linux scorer and I/O runtime remain unmeasured; see the [runtime report](runs/v37_lookup_runtime/runtime_compare.json).

submission37.zip SHA256: `{sha}`. Size: {archive.stat().st_size:,} bytes. All scored archives are preserved. `submission36_experimental.zip` is an earlier implementation that failed its runtime screen; use37 for the new trial.

''';readme.write_text(header+tail)
    active=f'''# Current project status

Work is complete. Next candidate: **submission37.zip**, public score unknown. Best confirmed remains **submission26.zip at0.65548**. All scored archives and checkpoints are preserved.

The learned model is36: parent35 `{config['parent']['name']}`, target1 blend{config['parent']['blend']}; target0 old-correction weight{config['old_weight']} and neural blend{config['neural_blend']}. It has64neurons, all922learned inputs and six zero padding columns. Runtime37 uses cubic lookup activations and contiguous projection rows. No weight quantization was shipped.

Reference audit: {old:.12f} to {new:.12f}, gain {gain:.12f}, paired95% interval [{low:.12f}, {high:.12f}]. Every-20-row gain {audit['gain_vs_public26'][1]:.12f}. Original unmasked holdout gain {holdout['gain']:.12f}, interval {holdout['paired_interval95']}. Historical validation reuse and inherited original-holdout exposure remain limitations.

Final runtime passed80,000independent streaming rows, resets, causality, and20,000bit-exact isolated ZIP rows. Matched-control conservative runtime estimate {minutes:.4f}minutes; actual Linux runtime is unmeasured. Raw current-host time is degraded and reported separately. Candidate SHA256 `{sha}`.

Experiments28,29,33,34 failed selection;30 failed audit;31,32 had uncertain positive audit gains.35 and36 improved the model;36's earlier implementation failed runtime.37 recovered speed without changing learned coefficients. No training or evaluation job remains running. Do not restart completed extraction.

- [Final worklog](../SUBMISSION37_WORKLOG.md)
- [Training](../SUBMISSION35_WORKLOG.md)
- [Correction selection](../SUBMISSION36_WORKLOG.md)
- [Outcome](v37_lookup_runtime/final_outcome.json)
- [Timing](v37_lookup_runtime/runtime_compare.json)
- [Public results](public_results.json)

Await a user-reported score for this exact archive before updating the confirmed best.
''';(ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text(active)
    worklog=ROOT/'SUBMISSION37_WORKLOG.md';text=worklog.read_text().split('\n## Final verified result\n')[0]
    text+=f'''\n## Final verified result

Reference audit gain {gain:.12f} over26, paired95% interval [{low:.12f}, {high:.12f}]. Every-20-row gain {audit['gain_vs_public26'][1]:.12f}; original unmasked holdout gain {holdout['gain']:.12f}, interval {holdout['paired_interval95']}.

All learned coefficients are retained, with six zero columns for alignment. The final implementation passed80,000independent full-context streaming rows, resets, future-suffix causality, Python3.11 syntax, ZIP CRC and20,000bit-exact isolated ZIP rows. Matched-control conservative runtime estimate {minutes:.4f}minutes; raw host and normalized timings are both recorded. Actual Linux runtime and public improvement remain unverified.

Archive `submission37.zip`, {archive.stat().st_size:,}bytes, SHA256 `{sha}`. All scored archives are preserved. Results are in `runs/v37_lookup_runtime/`.
''';worklog.write_text(text)
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha,audit_gain=gain,control_normalized_minutes=minutes,public_score=None)),flush=True)


if __name__=='__main__':main()
