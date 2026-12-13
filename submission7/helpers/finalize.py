"""Finish verification, runtime comparison, archive isolation and documentation."""
from pathlib import Path
import sys,json,time,traceback
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from submission7.helpers.package_final import export,verify,package
from submission7.helpers.benchmark_final import main as benchmark
RUN=ROOT/'runs/v7_pack';RUN.mkdir(exist_ok=True,parents=True)


def status(phase,**extra):
    record=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    (RUN/'status.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


def document():
    report=json.loads((ROOT/'runs/v7_adapt_audit/chosen_report.json').read_text())
    uncertainty=json.loads((ROOT/'runs/v7_adapt_audit/chosen_audit_uncertainty.json').read_text())
    timing=json.loads((RUN/'runtime.json').read_text());manifest=json.loads((RUN/'manifest.json').read_text())
    checked=json.loads((ROOT/'submission7/verification.json').read_text())
    rows=[]
    for label,key in [('Official selection, 468 sequences','selection_official'),('Official audit, 936 sequences','audit_official'),
                      ('Official held-out, 1,404 sequences','heldout_combined_official'),('Every-20th audit moment','audit_alternate'),
                      ('Every-20th held-out moment','heldout_combined_alternate')]:
        d=report['scores'][key]['models'];rows.append('| '+label+' | '+' | '.join(f"{d[m]['mean']:.9f}" for m in ('submission4','submission6','selected_tree'))+' |')
    ci=uncertainty['comparisons']['official_selected_tree_vs_submission4']['mean_gain_interval95']
    metrics=timing['median_microseconds_per_row'];projection=timing['projected_callback_minutes_39400000_rows']
    text=f'''# Submission7 development and verification

The archive is `submission7.zip` ({manifest['bytes']:,} bytes).
SHA-256: `{manifest['sha256']}`.

The public leaderboard score remains unknown. These experiments do **not** establish
that this candidate exceeds the requested public score of 0.6650. The local gain is
small; a public/private leaderboard gain is uncertain.

## Delivered model

The existing supplied GRU is frozen. Submission7 adds a nonlinear, target-weighted
residual using 324 causal book/trade/temporal features plus the two submission4 raw
predictions. The features include side summaries, instrument differences, four EMA
timescales and two lags. Component identifiers are not assumed to encode depth order.

The additional trees train on **469 supplied validation sequences**, groups divisible
by four, with **214,685 sampled scored rows** (every fourth scored row). The complete
20,000-row context of each sequence generates causal features. This is permitted
supplied-data adaptation, not newly trained recurrent weights. Prior backbone/readout
weights also retain their earlier original-train fitting. No external market data is used.

Target 0 uses submission4 plus 8 residual trees at blend 1.0. Target 1 uses submission6
plus 275 residual trees at blend 0.25. Output calibration remains scale 1.5/power 1.0
for target 0 and scale 1.0/power 0.85 for target 1. Checkpoints use the actual Global WP
selection metric. Full selection also compares the earlier pilot and MSE-selected trees.

All histories reset between sequences; warm-up rows update state. Neither sequence
identifiers, targets nor the scoring mask are prediction features. No future rows or
whole-sequence normalization enter predictions.

## Sequence-disjoint evaluation

Groups `%4==0` train the added components and are excluded from these results.
Groups `%4==2` select model, base and blend (468 sequences); odd groups audit the
frozen choices (936 sequences). The supplied validation set has been repeatedly
inspected throughout development, so this audit is not a wholly unseen competition test.

| Comparison | submission4 | submission6 | submission7 |
|---|---:|---:|---:|
{chr(10).join(rows)}

The paired 2,000-replicate whole-sequence bootstrap gives a 95% interval of
[{ci[0]:.9f}, {ci[1]:.9f}] for the audit mean gain over submission4. It includes zero.
The gain over submission6 is also uncertain. The full report is in
`runs/v7_adapt_audit/chosen_report.json`; bootstrap results are in
`chosen_audit_uncertainty.json` beside it.

## Deployment and checks

The ZIP contains only inference files and weights, with `solution.py` at its root.
The residual trees are exported as C decisions and compiled locally by the scoring
container's provided `cc`/`gcc`. There are no downloads. The code uses a writable local
cache and includes the C source, rather than a Windows binary. Python/Numba handles
the recurrent state and temporal features. The documented scoring image includes
`build-essential`: <https://wundernn.io/connectome/docs/submission_guide>.

Verified {checked['rows_checked']:,} streaming rows against vectorized model inference,
plus 20,000 rows after independent ZIP extraction/import. Warm-up returns, shape,
finite float32 outputs, reset determinism, Python 3.11 syntax and ZIP integrity passed.
Tiny float32 changes can cross tree thresholds; the maximum measured per-target
WP drift across the four verification sequences was
{max(r['max_metric_drift'] for r in checked['sequence_results']):.12f}.
The tree export itself is checked against LightGBM and the independent tree traversal.

The original slow deployment variants were rejected before packaging. The final paired,
single-core Windows timing used logical CPU {timing['logical_cpu_affinity']} and one BLAS
thread. Median callback times: submission6 **{metrics['submission6']:.3f} us/row**;
submission7 **{metrics['submission7']:.3f} us/row**. Callback-only projections for
39.4 million test rows are {projection['submission6']:.2f} and
{projection['submission7']:.2f} minutes respectively. These exclude startup, loading and
scorer overhead and do not establish Linux server runtime compliance. Full details:
`runs/v7_pack/runtime.json`.

## Rejected experiments

- A raw tree model improved selection by 0.001438 but declined by 0.000132 on its audit.
- A prediction/GRU-history readout declined by 0.003217 on its audit.
- Importance weighting did not improve its controlled selection comparison.
- Kernel and mixed-sequence MLP pilots gave negligible gains.

## Reproduction

Run from the repository root using `venv/Scripts/python.exe`:

```powershell
venv/Scripts/python.exe submission7/helpers/adapt_tree.py cache --groups 1873
venv/Scripts/python.exe submission7/helpers/adapt_tree.py train --groups 1873 --name corr --train-stride 4 --selection-stride 8 --metric-wp --rounds 600
venv/Scripts/python.exe submission7/helpers/choose_candidate.py
venv/Scripts/python.exe submission7/helpers/audit_adapt.py --name chosen --groups 1873
venv/Scripts/python.exe submission7/helpers/finalize.py
```

Candidate selection also expects the preserved `pilot` and `final` model files under
`runs/v7_adapt_tree`. `finalize.py` verifies the frozen candidate, benchmarks it, packages
the exact tested files, checks isolated imports and writes this report. Model training,
predictions, settings, uncertainty and deployment diagnostics remain under `runs/v7_*`.
'''
    (ROOT/'SUBMISSION7_WORKLOG.md').write_text(text,encoding='utf-8')
    readme=(ROOT/'README.md').read_text(encoding='utf-8')
    readme=readme.replace('## Latest candidate: submission6, 2026-10-18','## Previous candidate: submission6, 2026-10-18')
    if '## Latest candidate: submission7' not in readme:
        title,rest=readme.split('\n',1)
        entry='''

## Latest candidate: submission7, 2026-10-20

Upload [submission7.zip](submission7.zip). It combines the frozen GRU with a compact
nonlinear residual and a CPU implementation verified after ZIP extraction.

On the same 936-sequence audit, submission4 scores 0.678436, submission6 scores
0.678998, and submission7 scores 0.679089. The gain is small and uncertain; the
public score is unknown and the requested 0.6650 public threshold is **not verified**.
See [submission7 worklog](SUBMISSION7_WORKLOG.md) for sequence splits, full results,
runtime measurements and reproduction commands.
'''
        readme=title+entry+rest
        (ROOT/'README.md').write_text(readme,encoding='utf-8')


def main():
    log=(RUN/'finalize.log').open('w',encoding='utf-8',buffering=1)
    sys.stdout=log;sys.stderr=log
    try:
        status('export');stage=export('chosen')
        status('verify_streaming');verify(stage,'chosen')
        status('benchmark');benchmark()
        status('package_and_isolated_check');package(stage,'chosen')
        status('document');document()
        status('complete',archive=str(ROOT/'submission7.zip'))
    except Exception as error:
        status('failed',error=str(error));traceback.print_exc();raise


if __name__=='__main__':main()
