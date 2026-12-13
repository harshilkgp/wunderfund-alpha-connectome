"""Recommend only the exact candidate that passed quality and deployment checks."""
from pathlib import Path
import json,hashlib,zipfile
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v29_cnn_adapt'


def main():
    outcome=json.loads((RUN/'final_outcome.json').read_text());audit=json.loads((RUN/'audit_report.json').read_text())
    timing=json.loads((RUN/'runtime_serial.json').read_text());config=json.loads((RUN/'frozen_selection.json').read_text())
    assert outcome['quality_gate_passed'] and outcome['local_runtime_screen_passed'] and outcome['standalone_verification']['bit_exact']
    archive=Path(outcome['archive']);assert archive.resolve()==(ROOT/'submission29.zip').resolve()
    sha=hashlib.sha256(archive.read_bytes()).hexdigest();assert sha==outcome['sha256']
    assert hashlib.sha256((ROOT/'submission26.zip').read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and 'solution.py' in z.namelist()
    minutes=timing['conservative_callback_plus_startup_minutes'];score=audit['official']['weighted_pearson'];prior=audit['public26']['weighted_pearson']
    gain=audit['gain_vs_public26'][0];lower=audit['paired_bootstrap_interval95'][0][0];upper=audit['paired_bootstrap_interval95'][1][0]
    candidate=dict(version='submission29',archive=archive.name,sha256=sha,public_score=None,local_audit=score,
        quality_gate_passed=True,local_runtime_screen_passed=True,conservative_local_minutes=minutes,archive_retained=True)
    path=ROOT/'runs/public_results.json';results=json.loads(path.read_text());results['unscored_candidates']['submission29']=candidate
    results['latest_candidate']=candidate
    for version,run,quality,runtime in ((28,'v28_memory_adapt',False,None),(29,'v29_cnn_adapt',True,True)):
        results['latest_experiments'][f'submission{version}']=dict(quality_gate_passed=quality,local_runtime_screen_passed=runtime,outcome_file=f'runs/{run}/final_outcome.json')
    results['archive_note']='submission26.zip is best confirmed at 0.65548. submission29.zip is a verified local candidate with public score unknown; submission7.zip/model23 and submission14.zip remain retained.'
    results['artifact_updated_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(results,indent=2)+'\n')
    readme=ROOT/'README.md';tail='## Data'+readme.read_text().split('## Data',1)[1]
    tail=tail.replace('The latest neural workflow is in `submission26/helpers/`; dense feature preparation is in `submission25/helpers/`.','The latest adaptation workflow is in `submission29/helpers/`; fitting inputs are shared with `submission28/helpers/`.')
    tail=tail.replace('[Current worklog](SUBMISSION25_WORKLOG.md): model26 methods, comparisons and verification.','[Current worklog](SUBMISSION29_WORKLOG.md): model29 methods, comparisons and verification.')
    tail=tail.replace('runs/v26_dense_neural/final_outcome.json','runs/v29_cnn_adapt/final_outcome.json')
    header=f'''# Alpha Connectome: ML competition by Wunder Fund

## Current submissions

Use **[submission29.zip](submission29.zip)** as the next candidate. It adapts the final causal CNN block and existing readouts in the confirmed model26 architecture. Its public score is unknown.

| ZIP | Purpose | Confirmed public score |
|---|---|---:|
| [submission29.zip](submission29.zip) | New verified local candidate | Awaiting result |
| [submission26.zip](submission26.zip) | Best confirmed submission | 0.65548 |
| [submission7.zip](submission7.zip) | Previous model23 | 0.65534 |
| [submission14.zip](submission14.zip) | Earlier baseline | 0.65510 |

The frozen 936-sequence local audit improved from **{prior:.9f}** to **{score:.9f}**, a gain of **{gain:.9f}** over model26. The paired 95% gain interval is **[{lower:.9f}, {upper:.9f}]**. Historical validation reuse and inherited original-holdout label exposure limit generalization claims. See the [worklog](SUBMISSION29_WORKLOG.md).

The candidate passed 80,000 independent streaming rows, sequence reset and causality checks, ZIP integrity, and 20,000 bit-exact rows from an isolated ZIP. The conservative single-CPU local callback-plus-startup estimate is **{minutes:.2f} minutes**; actual Linux scorer and I/O runtime remain unmeasured.

submission29.zip SHA256: `{sha}`. Size: {archive.stat().st_size:,} bytes. All scored archives are preserved.

'''
    readme.write_text(header+tail)
    active=f'''# Current project status

Experiment29 is complete. The next candidate is **submission29.zip**, with public score unknown. Best confirmed remains **submission26.zip at 0.65548**. All scored archives are preserved.

The selected complete checkpoint is `{config['name']}`. Selection gain over model26: {config['selection_gain_vs_public26']:.12f}. The unchanged checkpoint passed the 936-sequence audit: {prior:.12f} to {score:.12f}, gain {gain:.12f}; paired 95% interval [{lower:.12f}, {upper:.12f}]. Every-20-row diagnostic gain: {audit['gain_vs_public26'][1]:.12f}.

The archive passed 80,000 independent streaming rows, sequence resets, future-suffix causality, 20,000 bit-exact isolated ZIP rows, and the serial single-CPU runtime screen ({minutes:.4f} minutes conservative local estimate). Actual Linux runtime and public score remain unmeasured. Python runtime sources are unchanged from model26; the first five CNN blocks, entire SSM, GRU, stacking and trees remain frozen.

Candidate SHA256: `{sha}`. Best confirmed26 SHA256: `81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55`.

Experiment28 was rejected on selection (gain -0.000010966779), without auditing or packaging. All experiment28/29 fitting caches and checkpoints remain available. No training or evaluation job remains running.

- [Current worklog](../SUBMISSION29_WORKLOG.md)
- [Final candidate](v29_cnn_adapt/final_outcome.json)
- [Audit](v29_cnn_adapt/audit_report.json)
- [Runtime](v29_cnn_adapt/runtime_serial.json)
- [Public results](public_results.json)

Historical validation reuse and inherited original-holdout exposure limit generalization claims. Await a user-reported score for this exact archive before updating the confirmed best.
'''
    (ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text(active)
    worklog=ROOT/'SUBMISSION29_WORKLOG.md';text=worklog.read_text();marker='\n## Final verified result\n'
    text=text.split(marker)[0]
    text+=f'''{marker}
Selected `{config['name']}` on all 468 selection sequences, gain {config['selection_gain_vs_public26']:.12f}. Frozen audit on 936 odd sequences: model26 {prior:.12f}, candidate29 {score:.12f}, gain {gain:.12f}; paired 95% interval [{lower:.12f}, {upper:.12f}]. Every-20-row diagnostic gain {audit['gain_vs_public26'][1]:.12f}.

All runtime Python sources are byte-identical to model26. Independent 80,000-row streaming conversion, reset repeatability, future-suffix causality, isolated 20,000-row bit-exact checks and ZIP CRC passed. Conservative local runtime {minutes:.4f} minutes; actual Linux runtime and public improvement remain unverified.

Archive: `submission29.zip`, {archive.stat().st_size:,} bytes, SHA256 `{sha}`. Best confirmed model26 and all other scored archives are preserved. Results are in `runs/v29_cnn_adapt/`.
'''
    worklog.write_text(text)
    print(json.dumps(dict(archive=str(archive),sha256=sha,audit_gain=gain,conservative_minutes=minutes,public_score=None)),flush=True)


if __name__=='__main__':main()
