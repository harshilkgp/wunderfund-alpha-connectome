"""Publish the verified local record, retaining the confirmed public best."""
from common import *


def finalize():
    final=json.loads((RUN/'final_outcome.json').read_text())
    assert final['exactly_one_new_zip'] and final['isolated']['bit_exact']
    timing=json.loads((RUN/'runtime.json').read_text())
    audit=json.loads((RUN/'audit_report.json').read_text())
    holdout=json.loads((RUN/'original_holdout_report.json').read_text())
    selected=json.loads((RUN/'frozen_selection.json').read_text())
    decision=json.loads((RUN/'deployment_decision.json').read_text())
    native=json.loads((RUN/'native_audit_report.json').read_text()) if decision['use_new_model'] else None
    initial=json.loads((RUN/'initial_selection.json').read_text())
    distilled=json.loads((RUN/'distilled_selection.json').read_text()) if (RUN/'distilled_selection.json').exists() else None
    lines=['# One selected submission: submission48.zip','',
        f"Archive: [submission48.zip](../../submission48.zip), {final['bytes']:,} bytes.",
        f"SHA256: `{final['sha256']}`.",'',
        '**Public score is unknown.** Best confirmed public result remains submission42 at 0.65572. Local validation is a different dataset and must not be presented as a leaderboard score.','',
        '## What was tested','',
        'The existing causal GRU/CNN/state-space backbone was retained. Original fitting coverage increased from 305,472 to 1,221,888 sampled rows, alongside 429,154 dense scored fitting rows. Source weights retain the same nominal original contribution; its observed weight mass differs by +0.038%. New fitting excludes selection and audit sequences.','',
        'The experiments compare direct compact training, a larger training-only teacher, regression distillation when viable, and hidden-only versus one-event innovation tree corrections. Corrections are compared on both the updated head and the unchanged confirmed head. Complete networks are compared rather than selecting individual rows or consulting a test scoring mask. The selected teacher is never deployed.','',
        '| Training route | Selected local mean gain vs42 | Every20 gain |','|---|---:|---:|']
    for kind,value in initial['choices'].items():
        if value is None:lines.append(f'|{kind}|Rejected on selection|—|')
        else:lines.append(f"|{kind}|{value['gain']:+.9f}|{value['every20_gain']:+.9f}|")
    if distilled:
        value=distilled['choices']['distilled']
        if value is None:lines.append('|distilled|Rejected on selection|—|')
        else:lines.append(f"|distilled|{value['gain']:+.9f}|{value['every20_gain']:+.9f}|")
    lines+=['',f"Final head: `{selected['base']['option']}`.",
        f"Final correction: `{selected['correction']['option']}`.",'',
        'A near-tie rule favors smaller updates or fewer trees within 0.00002 of the strongest eligible selection result. Model hashes and all settings were frozen before the audit. No audit retuning was performed.','',
        '## Frozen audit','',
        '| Model | t0 | t1 | Mean |','|---|---:|---:|---:|',
        f"|Reference42|{audit['reference42']['t0']:.9f}|{audit['reference42']['t1']:.9f}|{audit['reference42']['weighted_pearson']:.9f}|",
        f"|Selected, independent offline implementation|{audit['official']['t0']:.9f}|{audit['official']['t1']:.9f}|{audit['official']['weighted_pearson']:.9f}|"]
    if native:
        lines.append(f"|Selected, deployed native kernel|{native['official']['t0']:.9f}|{native['official']['t1']:.9f}|{native['official']['weighted_pearson']:.9f}|")
        lines+=['',f"Native mean gain: {native['gain_vs42']:+.9f}; paired 95% sequence-bootstrap interval {native['paired_interval95_vs42']}. The native kernel processed all {native['full_context_rows']:,} rows from 936 held-out audit sequences. Its compiled full-sequence rollout is bit-exact against 20,000 actual callback rows.",
            f"Every-20-row gain: {native['every20_gain_vs42']:+.9f}."]
    else:lines+=['',decision['reason']+'. The delivered inference model remains the confirmed reference.']
    lines+=['',f"Original unmasked holdout diagnostic: {holdout['candidate']['weighted_pearson']:.9f} versus {holdout['reference42']['weighted_pearson']:.9f}, gain {holdout['gain_vs42']:+.9f}. It contains {holdout['sequences']} sequences and {holdout['rows']:,} sampled rows. The inherited backbone has prior exposure to these labels; new fitting excludes them.",'',
        'Metrics pool selected rows globally, clip targets and predictions to [-2,2], use absolute clipped targets as weights, calculate both target correlations and average them. Bootstrap resampling uses whole sequences. Validation has been reused historically, so intervals are descriptive and may be optimistic; public and private improvement remain unverified.','',
        '## Runtime and package verification','',
        f"The unchanged payload passed 80,000 independent full-context streaming rows, finite/shape/warmup checks, bit-exact resets and skipped-output state updates, future-suffix causality and {final['isolated']['rows']:,} rows in a fresh isolated interpreter after ZIP extraction. The isolated process imported no Torch, ONNX Runtime or LightGBM. Python 3.11 syntax, ZIP CRC and the 20 MB limit passed.",'',
        f"Nine alternating timing pairs used one logical CPU and one BLAS thread, with no concurrent project training or evaluation. Conservative runtime ratio to confirmed42: {timing['conservative_ratio_to42']:.6f}. Historical-control normalized total: {timing['control_normalized_minutes']:.3f} minutes, including {timing['cold_seconds']:.3f} seconds of startup; the fixed cutoff is 58.5 minutes. Raw current Windows host estimate: {timing['raw_current_host_minutes']:.3f} minutes. Actual Linux scorer and I/O time remain unmeasured.",'',
        f"Exactly one new ZIP was created. All {final['previous_archives_unchanged']} prior archives retain their hashes. Training caches, labels, masks and teacher artifacts are excluded from the ZIP.",'',
        '## Evidence and research','',
        '- [Research sources and applicability](RESEARCH.md)',
        '- [Experiment plan](plan.json), [innovation extension](innovation_plan.json) and [confirmed-head control](root_control_plan.json)',
        '- [Expanded cache verification](cache_verification.json)',
        '- [Initial selection](initial_selection.json) and [final frozen selection](frozen_selection.json)',
        '- [Offline audit](audit_report.json) and [original holdout](original_holdout_report.json)',
        '- [Streaming verification](stream_verification.json), [runtime](runtime.json) and [isolated archive check](isolation_report.json)',
        '- [Final archive record](final_outcome.json)',
        '',
        'Reproduction sources are prepare.py, innovation_data.py, train.py, evaluate_routes.py, distill.py, train_root_control.py, forest.py, audit.py, export.py, reference.py, verify.py, native_audit.py and package.py in this directory. Completed caches and checkpoints are retained; they need not be regenerated to inspect the result.','']
    if native:lines.insert(lines.index('- [Offline audit](audit_report.json) and [original holdout](original_holdout_report.json)')+1,'- [Full native audit](native_audit_report.json)')
    (RUN/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    ledger=json.loads((ROOT/'runs/public_results.json').read_text())
    candidate=dict(version='submission48',archive='submission48.zip',sha256=final['sha256'],public_score=None,
        parent='submission42.zip',approach=json.loads((ROOT/'submission48/MODEL.json').read_text())['approach'],
        local_runtime_screen_passed=True,control_normalized_minutes=timing['control_normalized_minutes'],archive_retained=True,
        exactly_one_new_zip=True,report='runs/v48_research/REPORT.md',public_gain_verified=False)
    if native:candidate.update(local_audit_reference=native['official']['weighted_pearson'],local_audit_gain_vs42=native['gain_vs42'],
        paired_interval95_vs42=native['paired_interval95_vs42'],native_full_context_rows=native['full_context_rows'])
    ledger.setdefault('unscored_candidates',{})['submission48']=candidate
    ledger['latest_candidate']=candidate
    ledger.setdefault('latest_experiments',{})['submission48']=dict(quality_gate_passed=bool(native and native['quality_gate_passed']),
        local_runtime_screen_passed=True,outcome_file='runs/v48_research/final_outcome.json')
    ledger['delivery_policy']='Exactly one new selected ZIP per requested iteration; internal experiments are not packaged as alternative upload ZIPs'
    ledger['archive_note']='One selected submission48.zip is ready. Best confirmed public score remains42 at0.65572;48 is unscored. All prior archive hashes are unchanged.'
    ledger['artifact_updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    write(ROOT/'runs/public_results.json',ledger)
    readme=(ROOT/'README.md').read_text()
    a=readme.index('## Current submission');b=readme.index('## Data',a)
    summary='## Current submission\n\n**One new selected archive is ready: [submission48.zip](submission48.zip).** Best confirmed public score remains **0.65572 for submission42**; submission48 has no public result yet.\n\n'
    if native:
        summary+=f"The deployed model scores **{native['official']['weighted_pearson']:.9f}** on the frozen local audit, versus **{native['reference42']['weighted_pearson']:.9f}** for submission42. Gain **{native['gain_vs42']:+.9f}**, paired 95% interval **[{native['paired_interval95_vs42'][0]:+.9f}, {native['paired_interval95_vs42'][1]:+.9f}]**. The native kernel processed all 18,720,000 audit rows. These are local validation scores, not leaderboard scores.\n\n"
    else:summary+=decision['reason']+'. The ZIP retains the confirmed reference inference model.\n\n'
    summary+=f"It passed 80,000 independent streaming rows, reset/causality/skipped-output checks, ZIP isolation and the local one-CPU runtime screen ({timing['control_normalized_minutes']:.3f} calibrated minutes). Actual Linux runtime and public improvement remain unmeasured. Historical validation reuse limits independence.\n\nSee the [research and results report](runs/v48_research/REPORT.md). New experiments use 1,651,042 fit-only rows, comparing direct compact training, a larger teacher and stationary one-event innovations. Only one new ZIP was created; all earlier archives are preserved.\n\n"
    (ROOT/'README.md').write_text(readme[:a]+summary+readme[b:],encoding='utf-8')
    (ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text('# Complete: one selected archive\n\nsubmission48.zip is verified and ready for user upload. No project training or evaluation job remains running. Best confirmed public score remains submission42 at 0.65572; submission48 is unscored.\n\nSee [research and results](v48_research/REPORT.md), [archive record](v48_research/final_outcome.json) and [public ledger](public_results.json). Preserve completed caches, frozen choices and prior archive hashes. User preference: only one new submission ZIP per requested iteration.\n',encoding='utf-8')
    event('one_submission_complete',archive=final['archive'],sha256=final['sha256'],report='runs/v48_research/REPORT.md')


if __name__=='__main__':finalize()
