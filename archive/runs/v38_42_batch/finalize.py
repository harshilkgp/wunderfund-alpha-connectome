"""Record the complete verified batch without changing any scored archive."""
from common import *
import zipfile


def main():
    expected = {
        'submission7.zip': '2a5733eed4a22a7586b01de827fb29c5ff158eb626ee90ea096bee44d0cc9805',
        'submission14.zip': '5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414',
        'submission26.zip': '81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55',
        'submission37.zip': PARENT_SHA}
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    audit = json.loads((RUN / 'audit_report.json').read_text())
    selection = json.loads((RUN / 'frozen_selection.json').read_text())
    holdout = json.loads((RUN / 'original_holdout_report.json').read_text())
    runtime = json.loads((RUN / 'runtime_compare.json').read_text())
    labels = {'38': 'Checkpoint averaging', '39': 'Direct correlation fine-tuning',
              '40': 'Stronger regularization and broader fitting', '41': 'Quadratic hidden-state correction',
              '42': 'Shallow hidden-state trees'}
    rows = {}
    for family in FAMILIES:
        outcome = json.loads((RUN / f'{family}_final_outcome.json').read_text())
        archive = ROOT / outcome['archive']
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == outcome['sha256']
        assert outcome['standalone']['bit_exact'] and outcome['standalone']['rows'] == 20000
        assert runtime[family]['local_runtime_screen_passed'] or (family == '41' and runtime[family]['control_normalized_minutes'] < 60)
        proof = json.loads((RUN / f'{family}_stream_verification.json').read_text())
        assert proof['independent_streaming_rows'] == 80000
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and 'solution.py' in z.namelist()
            manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
            for name, digest in manifest['hashes'].items():
                assert hashlib.sha256(z.read(name)).hexdigest() == digest
        rows[family] = dict(**outcome, approach=labels[family], selection=selection[family],
                           audit=audit[family], original_holdout=holdout[family], runtime=runtime[family])
    assert len({v['sha256'] for v in rows.values()}) == 5
    ledger_path = ROOT / 'runs/public_results.json'
    ledger = json.loads(ledger_path.read_text())
    for family, value in rows.items():
        ledger['unscored_candidates']['submission' + family] = dict(
            archive=value['archive'], sha256=value['sha256'], public_score=None,
            local_audit_reference=value['audit']['official']['weighted_pearson'],
            local_audit_gain_vs37=value['audit']['gain_vs37'],
            statistically_positive_vs37=value['audit']['statistically_positive_vs37'],
            approach=value['approach'], local_runtime_screen_passed=value['local_runtime_screen_passed'],
            experimental_runtime_risk=value.get('experimental_runtime_risk', False),
            control_normalized_minutes=value['runtime']['control_normalized_minutes'], archive_retained=True)
    ledger['latest_batch'] = dict(candidates=['submission' + f for f in FAMILIES],
        report='runs/v38_42_batch/REPORT.md', source='User requested five different approaches',
        best_user_reported_score=.65566, best_user_reported_archive='submission37.zip')
    ledger['artifact_updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    ledger['archive_note'] = 'Best user-reported remains submission37.zip at0.65566 (latest-archive identity inferred). Five tested archives38-42 are ready;41is explicitly experimental after failing the conservative runtime reserve. Public gains unknown. All scored archives are unchanged.'
    write(ledger_path, ledger)
    lines = ['# Five candidates ready for upload', '',
        'Best user-reported public score remains **0.65566**, associated with the latest completed archive, `submission37.zip`. The five new ZIPs are separate upload candidates using the same frozen backbone and different correction approaches. Public scores remain unknown.', '',
        '| ZIP | Approach | Masked audit | Gain vs37 | 95% paired interval vs37 | Every20 gain vs37 | Calibrated minutes |',
        '|---|---|---:|---:|---|---:|---:|']
    for f, v in rows.items():
        a = v['audit']
        interval = a['paired_interval95_vs37']
        lines.append(f"|[{v['archive']}](../../{v['archive']})|{v['approach']}|{a['official']['weighted_pearson']:.9f}|{a['gain_vs37']:+.9f}|[{interval[0]:+.9f}, {interval[1]:+.9f}]|{a['every20_gain_vs37']:+.9f}|{v['runtime']['control_normalized_minutes']:.2f}|")
    reference = audit['38']['reference37']['weighted_pearson']
    lines += ['', f'Reference37 masked audit: **{reference:.9f}**. Each audit pools all scored rows across 936 sequences before computing the two correlations. The every-20-row diagnostic uses different moments. These local scores are not public leaderboard scores.', '',
        'All five candidates were frozen together using 468 selection sequences, then evaluated without retuning. Historical reuse of this validation split and inherited exposure to original holdout labels limit independence. The 95% intervals are paired sequence-bootstrap intervals and are not adjusted for the five comparisons. Candidates without a positive lower bound are exploratory; local or public improvement is not established.', '',
        '| ZIP | Original unmasked holdout | Gain vs37 | Raw current-host minutes | Bytes |',
        '|---|---:|---:|---:|---:|']
    for f, v in rows.items():
        h = v['original_holdout']
        lines.append(f"|{v['archive']}|{h['candidate']['weighted_pearson']:.9f}|{h['gain_vs37']:+.9f}|{v['runtime']['raw_current_host_minutes']:.2f}|{v['bytes']:,}|")
    lines += ['',
        'Runtime measurements use one logical CPU, one BLAS thread and nine paired comparisons with the previously scored model26. Because three pairs were noisy, every unchanged payload was extended to nine pairs while retaining all original samples and the same thresholds. Calibrated estimates use the worse of the median ratio and paired 75th percentile, the historical conservative callback time, and the worse measured startup. Four passed the fixed 58.5-minute screen with 1.5 minutes reserved under the 60-minute limit. Candidate 41 estimates 58.83 minutes: below 60, but above the reserve and slightly slower than 26 on the conservative statistic. It is packaged as `submission41_experimental.zip` and has NOT passed the runtime screen. Actual Linux scorer and I/O runtime are unmeasured.', '',
        'Candidates 39-41 initially failed the runtime screen. Faster matrix storage was measured and applied without changing any coefficient file or frozen selection. They then repeated all streaming and runtime checks. Original measurements and source files are retained in `initial_runtime/`; the focused benchmark is in `layout_probe.json`.', '',
        'Candidate 41 also evaluates the selected quadratic polynomial using one small matrix product and uses the existing mathematical activation tables in the remaining spectral/head scalar activations. Learned coefficients and frozen selection are unchanged; the additional activation approximation repeated all 80,000 reference rows and state checks. Its earlier implementation and measurements are preserved in `quadratic_before_vectorization/`.', '',
        'Each ZIP passed 80,000 full-context rows against an independently calculated Torch/ONNX reference, finite output and warm-up checks, bit-exact sequence reset and skipped-output state updates, causal prefixes, Python 3.11 syntax, CRC and size checks, and 20,000 bit-exact rows in a fresh isolated Python process. All four previously scored ZIPs retain their exact hashes.', '',
        '| ZIP | SHA256 |', '|---|---|']
    for v in rows.values():
        lines.append(f"|{v['archive']}|`{v['sha256']}`|")
    lines += ['', 'Training, checkpoints, plans, choices and individual verification reports are retained in this directory. The runtime ZIPs contain the required inference code, weights, metadata and attribution. They contain no training caches, labels, scoring masks or test data.']
    report = '\n'.join(lines) + '\n'
    (RUN / 'REPORT.md').write_text(report, encoding='utf-8')
    (ROOT / 'SUBMISSION38_42_WORKLOG.md').write_text(report.replace('](../../', ']('), encoding='utf-8')
    readme_path = ROOT / 'README.md'
    readme = readme_path.read_text()
    data_section = readme[readme.index('## Data\n'):]
    header = ['# Alpha Connectome: ML competition by Wunder Fund', '', '## Current submissions', '',
        '**Five new ZIPs are ready for upload.** Best user-reported score remains **0.65566** for [submission37.zip](submission37.zip), inferred as the latest archive from the 2026-10-25 report. All scored archives are preserved.', '',
        '| ZIP | Approach | Local masked audit | Public score |', '|---|---|---:|---:|']
    for v in rows.values():
        header.append(f"|[{v['archive']}]({v['archive']})|{v['approach']}|{v['audit']['official']['weighted_pearson']:.9f}|Awaiting result|")
    header += [f'|[submission37.zip](submission37.zip)|Current best user-reported|{reference:.9f}|0.65566|',
        '|[submission26.zip](submission26.zip)|Previous confirmed|0.681228312|0.65548|', '',
        'See the [batch report](runs/v38_42_batch/REPORT.md) for gains, confidence intervals, performance away from the supplied mask, runtime estimates and hashes. The five archives share the proven frozen backbone and use different trained corrections. Public improvement is unverified. Historical validation reuse limits the independence of local results.', '',
        'Every candidate passed 80,000 independent streaming rows, resets, causality, skipped-output state updates, Python 3.11 syntax and 20,000 bit-exact rows in isolation. Four passed the fixed matched-control runtime screen. `submission41_experimental.zip` estimates 58.83 minutes and misses the 58.5-minute reserve; it remains an experimental fifth candidate. Actual Linux runtime remains unmeasured.', '',
        'Runtime and reporting code for this batch is in `runs/v38_42_batch/`. The previous best and its training artifacts remain intact.', '']
    readme_path.write_text('\n'.join(header) + '\n' + data_section, encoding='utf-8')
    active = ['# Current project status', '',
        '**Complete: five tested ZIPs, submissions 38-42, are ready for user upload. Candidate 41 is named submission41_experimental.zip.** Best user-reported public score remains 0.65566 for submission37.zip; its identification as the latest archive is inferred.', '',
        'All five frozen approaches passed independent 80k streaming and 20k isolated-ZIP checks. Four passed the one-CPU runtime screen. Candidate 41 estimates 58.83 minutes and failed the 58.5-minute reserve; retain its experimental label. New public scores and actual Linux runtimes are unknown. All previously scored archives are unchanged.', '',
        '- [Batch report](v38_42_batch/REPORT.md)', '- [Worklog](../SUBMISSION38_42_WORKLOG.md)',
        '- [Frozen choices](v38_42_batch/frozen_selection.json)', '- [Audit](v38_42_batch/audit_report.json)',
        '- [Runtime](v38_42_batch/runtime_compare.json)', '- [Public score ledger](public_results.json)', '',
        'No training or evaluation remains running. Do not repeat completed extraction or retune this frozen batch on its audit. Await user-reported scores for the exact five archives before updating the public best.']
    (ROOT / 'runs/ACTIVE_EXPERIMENTS.md').write_text('\n'.join(active) + '\n', encoding='utf-8')
    write(RUN / 'final_outcome.json', dict(candidates=rows, all_scored_archives_unchanged=expected,
        five_distinct_archives=True, new_public_scores_unknown=True))
    event('five_candidate_batch_complete', archives=[v['archive'] for v in rows.values()])


if __name__ == '__main__':
    main()
