"""Verify delivered artifacts and publish a precise local comparison ledger."""
from common import *
import zipfile


def main():
    audit = json.loads((RUN / 'audit_report.json').read_text())
    selected = json.loads((RUN / 'frozen_selection.json').read_text())
    runtime = json.loads((RUN / 'runtime_compare.json').read_text())
    holdout = json.loads((RUN / 'original_holdout_report.json').read_text())
    expected = {'submission7.zip': '2a5733eed4a22a7586b01de827fb29c5ff158eb626ee90ea096bee44d0cc9805',
        'submission14.zip': '5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414',
        'submission26.zip': '81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55',
        'submission37.zip': '9270e223cd8021530f46fc656ed92e6e86445a8147ee3e2f46d5a27540831e87'}
    previous = json.loads((OLD / 'final_outcome.json').read_text())['candidates']
    for v in previous.values():
        expected[v['archive']] = v['sha256']
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    candidates = {}
    for family in FAMILIES:
        value = json.loads((RUN / f'{family}_final_outcome.json').read_text())
        archive = ROOT / value['archive']
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == value['sha256']
        assert value['standalone']['bit_exact'] and value['standalone']['rows'] == 20000
        assert runtime[family]['local_runtime_screen_passed']
        proof = json.loads((RUN / f'{family}_stream_verification.json').read_text())
        assert proof['independent_streaming_rows'] == 80000
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and 'solution.py' in z.namelist()
            manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
            for name, digest in manifest['hashes'].items():
                assert hashlib.sha256(z.read(name)).hexdigest() == digest
        candidates[family] = dict(**value, approach=FAMILIES[family], audit=audit[family],
            selection=selected[family], runtime=runtime[family], original_holdout=holdout[family])
    assert len({v['sha256'] for v in candidates.values()}) == 5
    ledger_path = ROOT / 'runs/public_results.json'; ledger = json.loads(ledger_path.read_text())
    for family, v in candidates.items():
        ledger['unscored_candidates']['submission' + family] = dict(archive=v['archive'], sha256=v['sha256'],
            approach=FAMILIES[family], parent='submission42.zip', public_score=None,
            local_audit_reference=v['audit']['official']['weighted_pearson'], local_audit_gain_vs42=v['audit']['gain_vs42'],
            statistically_positive_vs42=v['audit']['statistically_positive_vs42'], local_runtime_screen_passed=True,
            control_normalized_minutes=v['runtime']['control_normalized_minutes'], archive_retained=True)
    ledger['latest_batch'] = dict(candidates=['submission' + f for f in FAMILIES], parent='submission42.zip',
        report='runs/v43_47_batch/REPORT.md', best_confirmed_public_score=.65572)
    ledger['archive_note'] = 'Best confirmed remains submission42.zip at 0.65572. Five verified shallow-tree descendants 43-47 are ready; their public scores are unknown. All prior scored archives are unchanged.'
    ledger['artifact_updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write(ledger_path, ledger)
    lines = ['# Five shallow-tree descendants ready for upload', '',
        'Best confirmed public score: **0.65572 for submission42.zip**, explicitly identified by the user. The five new self-contained ZIPs retain its frozen backbone and neural head, and explore different shallow-tree corrections. Their public scores are unknown.', '',
        '| ZIP | Approach | Masked audit | Gain vs42 | Paired 95% interval vs42 | Every20 gain vs42 | Calibrated minutes |',
        '|---|---|---:|---:|---|---:|---:|']
    for family, v in candidates.items():
        a = v['audit']; ci = a['paired_interval95_vs42']
        lines.append(f"|[{v['archive']}](../../{v['archive']})|{v['approach']}|{a['official']['weighted_pearson']:.9f}|{a['gain_vs42']:+.9f}|[{ci[0]:+.9f}, {ci[1]:+.9f}]|{a['every20_gain_vs42']:+.9f}|{v['runtime']['control_normalized_minutes']:.2f}|")
    reference = audit['43']['reference42']['weighted_pearson']
    lines += ['', f'Submission 42 reference audit: **{reference:.9f}**. These local scores differ from public leaderboard scores. Correlations pool all selected rows across 936 sequences before averaging the two target scores.', '',
        'All five candidates were frozen together on 468 selection sequences before the audit, then retained without audit retuning. New training used the existing 734,626 fitting rows only: 305,472 original training samples and 429,154 samples from 469 validation fitting sequences. Source feature selection and leaf refitting used fitting labels only.', '',
        'Historical reuse of validation and inherited original-holdout label exposure limit independence. The paired bootstrap intervals are not adjusted for the five comparisons. A positive local mean alone does not establish improvement, and public improvement is unverified.', '',
        '| ZIP | Original unmasked holdout | Gain vs42 | Raw host minutes | Correction trees per target | Bytes |',
        '|---|---:|---:|---:|---:|---:|']
    for family, v in candidates.items():
        o = v['selection']['option']; trees = 32 if family == '47' else 32 + o['trees'] * (2 if family == '45' else 1)
        lines.append(f"|{v['archive']}|{v['original_holdout']['candidate']['weighted_pearson']:.9f}|{v['original_holdout']['gain_vs42']:+.9f}|{v['runtime']['raw_current_host_minutes']:.2f}|{trees}|{v['bytes']:,}|")
    lines += ['',
        'All five passed 80,000 full-context rows against an independent Torch/ONNX/LightGBM reference, finite output and warm-up checks, bit-exact reset and skipped-output state updates, causal prefixes, Python 3.11 syntax, ZIP CRC/size checks, and 20,000 bit-exact rows in fresh isolated Python processes. All prior archives retain their exact hashes.', '',
        'The runtime protocol was fixed before new selection scores. Submission 42 is the closest confirmed control. Each candidate used one logical CPU, one BLAS thread and nine alternating paired timing trials. Conservative timing uses the worse of the median ratio and paired 75th percentile. That ratio multiplies the historical calibrated callback time of 42, then newly measured startup is added. All estimates are below the 58.5-minute local cutoff, reserving 1.5 minutes under the platform limit. These are Windows estimates; actual Linux scorer and I/O runtime remain unmeasured.', '',
        'The first startup measurement for 43 spanned the overnight machine pause and is retained in `interrupted_measurements/`. Its startup was remeasured in a fresh process with wall and CPU time recorded; all nine original callback timing pairs were retained. Candidate 44 initially missed the local runtime screen. The frozen trees use 10 of 96 original inputs: the 86 unused gathers were removed and split positions remapped, preserving logical split features, thresholds and leaf values. It then repeated all streaming and timing checks. The previous implementation and measurements are retained in `before_feature_compaction/`.', '',
        'The [official competition FAQ](https://wundernn.io/connectome/docs/faq) specifies five submissions per day and a 60-minute CPU evaluation limit. Only supplied competition data were used; inference receives no targets or scoring mask.', '',
        '| ZIP | SHA256 |', '|---|---|']
    for v in candidates.values():
        lines.append(f"|{v['archive']}|`{v['sha256']}`|")
    lines += ['', 'All plans, fitting statistics, trained trees, frozen choices, audit moments and verification reports are retained in this directory. The ZIPs contain only inference code, weights, metadata and attribution.']
    report = '\n'.join(lines) + '\n'
    (RUN / 'REPORT.md').write_text(report, encoding='utf-8')
    (ROOT / 'SUBMISSION43_47_WORKLOG.md').write_text(report.replace('](../../', ']('), encoding='utf-8')
    readme_path = ROOT / 'README.md'; readme = readme_path.read_text()
    data = readme[readme.index('## Data\n'):].replace('[Current worklog](SUBMISSION37_WORKLOG.md)', '[Previous best worklog](SUBMISSION37_WORKLOG.md)')
    header = ['# Alpha Connectome: ML competition by Wunder Fund', '', '## Current submissions', '',
        '**Five new shallow-tree descendants of submission42 are ready for upload.** Best confirmed public score remains **0.65572 for [submission42.zip](submission42.zip)**. All scored archives are preserved.', '',
        '| ZIP | Approach | Local masked audit | Public score |', '|---|---|---:|---:|']
    for v in candidates.values():
        header.append(f"|[{v['archive']}]({v['archive']})|{v['approach']}|{v['audit']['official']['weighted_pearson']:.9f}|Awaiting result|")
    header += [f'|[submission42.zip](submission42.zip)|Confirmed root|{reference:.9f}|0.65572|', '',
        'See the [batch report](runs/v43_47_batch/REPORT.md) for gains, confidence intervals, unmasked tradeoffs, runtime estimates and hashes. All five passed 80,000 independent streaming rows and 20,000 isolated-ZIP rows, along with state and packaging checks. All passed the fixed local runtime screen. Actual Linux runtime and public gains remain unmeasured; historical validation reuse limits independence.', '',
        'The previous batch remains in the [38-42 report](runs/v38_42_batch/REPORT.md). Training and deployment for this batch are in `runs/v43_47_batch/`.', '']
    readme_path.write_text('\n'.join(header) + '\n' + data, encoding='utf-8')
    active = ['# Current project status', '',
        '**Complete: submission43.zip through submission47.zip are ready for user upload.** Best confirmed remains submission42.zip at 0.65572, explicitly reported by the user.', '',
        'All five descendants passed 80k independent streaming rows, state/causality checks, nine-pair one-CPU runtime screens against confirmed42, and 20k isolated-ZIP rows. Their public scores and actual Linux runtimes remain unknown. All previously scored archives are unchanged.', '',
        '- [Batch report](v43_47_batch/REPORT.md)', '- [Worklog](../SUBMISSION43_47_WORKLOG.md)',
        '- [Frozen choices](v43_47_batch/frozen_selection.json)', '- [Audit](v43_47_batch/audit_report.json)',
        '- [Runtime](v43_47_batch/runtime_compare.json)', '- [Public results](public_results.json)', '',
        'No training or evaluation job remains running. Do not repeat extraction or retune these frozen models on their audit. Await user-reported scores for the exact five ZIP hashes before updating the public best.']
    (ROOT / 'runs/ACTIVE_EXPERIMENTS.md').write_text('\n'.join(active) + '\n', encoding='utf-8')
    write(RUN / 'final_outcome.json', dict(candidates=candidates, preserved_archives=expected, distinct_zip_hashes=True,
        best_confirmed_public_score=.65572, best_confirmed_archive='submission42.zip', new_public_scores_unknown=True))
    event('five_shallow_descendants_complete', archives=[v['archive'] for v in candidates.values()])


if __name__ == '__main__':
    main()
