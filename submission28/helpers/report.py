"""Record only a verified next candidate; keep the public-scored archives intact."""
from pathlib import Path
import json,hashlib,zipfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v28_memory_adapt'


def main():
    outcome=json.loads((RUN/'final_outcome.json').read_text())
    assert outcome['quality_gate_passed'] and outcome['local_runtime_screen_passed']
    assert outcome['standalone_verification']['bit_exact']
    archive=Path(outcome['archive']);assert archive.resolve()==(ROOT/'submission28.zip').resolve()
    sha=hashlib.sha256(archive.read_bytes()).hexdigest();assert sha==outcome['sha256']
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;assert 'solution.py' in z.namelist()
    audit=json.loads((RUN/'audit_report.json').read_text());config=json.loads((RUN/'frozen_selection.json').read_text())
    runtime=json.loads((RUN/'runtime_serial.json').read_text());minutes=runtime['conservative_callback_plus_startup_minutes']
    now=datetime.now(timezone.utc).isoformat();score=audit['official']['weighted_pearson'];base=audit['public26']['weighted_pearson'];gain=score-base
    ci=[row[0] for row in audit['paired_bootstrap_interval95']]
    p=ROOT/'runs/public_results.json';results=json.loads(p.read_text())
    assert results['known_public_best']['score']==.65548
    candidate=dict(version='submission28',archive=archive.name,sha256=sha,public_score=None,local_audit=score,
                   local_gain_vs_public26=gain,quality_gate_passed=True,local_runtime_screen_passed=True,
                   conservative_local_minutes=minutes,archive_retained=True)
    results['unscored_candidates']['submission28']=candidate;results['latest_candidate']=candidate
    results['latest_experiments']['submission28']=dict(quality_gate_passed=True,local_runtime_screen_passed=True,outcome_file='runs/v28_memory_adapt/final_outcome.json')
    results['artifact_updated_utc']=now
    results['archive_note']='submission26.zip remains best confirmed at0.65548; submission28.zip is the new verified local candidate. Earlier scored archives remain preserved.'
    p.write_text(json.dumps(results,indent=2)+'\n')
    readme=ROOT/'README.md';old=readme.read_text();tail='## Data'+old.split('## Data',1)[1]
    tail=tail.replace('The latest neural workflow is in `submission26/helpers/`; dense feature preparation is in `submission25/helpers/`.','The latest adaptation workflow is in `submission28/helpers/`; earlier feature caches and models remain available.')
    tail=tail.replace('SUBMISSION25_WORKLOG.md','SUBMISSION28_WORKLOG.md').replace('model26 methods, comparisons and verification.','model28 methods, comparisons and verification.')
    tail=tail.replace('runs/v26_dense_neural/final_outcome.json','runs/v28_memory_adapt/final_outcome.json')
    header=f'''# Alpha Connectome: ML competition by Wunder Fund

## Current submissions

Submit **[submission28.zip](submission28.zip)** as the next candidate. It adapts existing temporal-memory/readout parameters while keeping the confirmed model26 inference architecture and parameter count.

| ZIP | Purpose | Confirmed public score |
|---|---|---:|
| [submission28.zip](submission28.zip) | New verified candidate | Awaiting result |
| [submission26.zip](submission26.zip) | Best confirmed submission | 0.65548 |
| [submission7.zip](submission7.zip) | Earlier model23 | 0.65534 |
| [submission14.zip](submission14.zip) | Earlier baseline | 0.65510 |

The frozen 936-sequence local audit improved from **{base:.9f}** to **{score:.9f}**, gain **{gain:.9f}**, with paired 95% gain interval **[{ci[0]:.9f}, {ci[1]:.9f}]**. The selected configuration is `{config['name']}`. Public improvement is unverified. See the [current worklog](SUBMISSION28_WORKLOG.md) for historical-validation limitations and reproduction details.

The ZIP passed 80,000 independent streaming rows, reset/causality checks, ZIP integrity and 20,000 bit-exact isolated ZIP rows. Conservative local single-CPU callback-plus-startup estimate: **{minutes:.2f} minutes**. Actual Linux scorer and I/O runtime remain unmeasured.

submission28.zip SHA256: `{sha}`. Size: {archive.stat().st_size:,} bytes.

'''
    readme.write_text(header+tail)
    active=f'''# Current project status

Work is complete. No training or evaluation job is running. **submission28.zip** is the next verified local candidate, with public score unknown. The best confirmed public score remains **0.65548** for submission26.zip.

## Current result

- Candidate: `{config['name']}`; same inference architecture and parameter count.
- Frozen local audit: {score:.9f}, versus model26's {base:.9f}; gain {gain:.9f}.
- Paired 95% gain interval: [{ci[0]:.9f}, {ci[1]:.9f}].
- Conservative local single-CPU estimate: {minutes:.2f} minutes; actual Linux runtime unmeasured.
- Passed 80,000 independent streaming rows, resets, causality, ZIP integrity and 20,000 bit-exact isolated ZIP rows.
- Archive: `submission28.zip`, SHA256 `{sha}`.

## Resume pointers

- [Worklog](../SUBMISSION28_WORKLOG.md)
- [Public score history](public_results.json)
- [Final outcome](v28_memory_adapt/final_outcome.json)
- [Frozen selection](v28_memory_adapt/frozen_selection.json)
- [Audit](v28_memory_adapt/audit_report.json)
- [Runtime](v28_memory_adapt/runtime_serial.json)

Helpers are in `submission28/helpers/`. The 1,493-sequence fit cache and 468-sequence fixed selection cache are complete. All four adaptation controls and their three EMA epochs are retained. Do not restart completed extraction/training just to resume work. Await a user-reported public score for this exact archive before changing the confirmed best. Historical validation reuse and inherited original-holdout label exposure limit generalization conclusions.
'''
    (ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text(active)
    log=ROOT/'SUBMISSION28_WORKLOG.md'
    log.write_text(log.read_text()+f'''\n\nFinal verified artifact, {now}: `submission28.zip`, {archive.stat().st_size} bytes, SHA256 `{sha}`. Audit {score:.12f} versus {base:.12f}, gain {gain:.12f}; paired 95% interval [{ci[0]:.12f}, {ci[1]:.12f}]. Conservative local runtime {minutes:.6f} minutes. Passed 80,000 independent streaming rows and 20,000 bit-exact isolated ZIP rows. Public score unknown.\n''')
    outcome['recommended_archive']=str(archive);outcome['recorded_utc']=now
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2))
    print(json.dumps(candidate))


if __name__=='__main__':main()
