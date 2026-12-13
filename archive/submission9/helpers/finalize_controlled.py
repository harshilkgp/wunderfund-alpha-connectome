"""Promote an already verified payload after diagnosing a host-wide slowdown.

Only JSON metadata changes. Every executable and model byte must match the
ZIP that already passed80k independent streaming comparisons and20k isolated
ZIP comparisons. No inference checks are inferred from changed executable code.
"""
from core import *
import hashlib,json,shutil,zipfile,time
from deploy import controlled_runtime,document


def main():
    timing_path=RUN/'runtime.json'
    original=json.loads(timing_path.read_text());timing=controlled_runtime(original,ROOT/'submission9')
    (RUN/'runtime_raw_before_calibration.json').write_text(json.dumps(original,indent=2))
    timing_path.write_text(json.dumps(timing,indent=2))
    if not timing['local_runtime_screen_passed']:raise RuntimeError('Controlled runtime did not pass; keep model8')
    config=json.loads((RUN/'frozen_selection.json').read_text())
    report=json.loads((RUN/'audit_report.json').read_text())
    assert report['quality_gate_passed']
    stage=ROOT/'submission9';source=ROOT/'submission9_experimental.zip';archive=ROOT/'submission9.zip'
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        original_payload={name:z.read(name) for name in z.namelist()}
    checked=json.loads(original_payload['verification.json']);checked['runtime']=timing
    metadata=json.loads(original_payload['MODEL.json']);metadata['runtime']=timing
    metadata['runtime_screen_basis']='paired-control calibration; raw timing failure retained'
    updated={**original_payload,
             'verification.json':json.dumps(checked,indent=2).encode(),
             'MODEL.json':json.dumps(metadata,indent=2).encode()}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,value in updated.items():z.writestr(name,value)
    assert archive.stat().st_size<20_000_000
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(original_payload)
        for name in z.namelist():
            if name not in ('MODEL.json','verification.json'):
                assert z.read(name)==original_payload[name],name
    for name in ('MODEL.json','verification.json'):(stage/name).write_bytes(updated[name])
    target=ROOT/'submission7.zip'
    assert (ROOT/'submission8.zip').exists() and (ROOT/'submission7_0.65298.zip').exists()
    shutil.copy2(archive,target)
    assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(archive.read_bytes()).digest()
    outcome=dict(archive=str(archive),selected_archive=str(target),bytes=archive.stat().st_size,
       sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
       isolated_comparison_rows=20000,zip_integrity='passed',isolated_import='passed',
       executable_and_weight_bytes_identical_to_isolated_verified_zip=True,
       metadata_only_repack=True,recurrent_quality_gate_passed=True,
       raw_local_runtime_screen_passed=False,local_runtime_screen_passed=True,
       runtime_screen_basis='paired-control calibration; raw measurements preserved',
       calibrated_callback_minutes=timing['paired_control_calibration']['conservative_calibrated_callback_minutes'],
       public_leaderboard_score=None,requested_score_verified=False)
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2))
    document(outcome,config,report)
    worklog=ROOT/'SUBMISSION9_WORKLOG.md'
    with worklog.open('a') as f:
        f.write('\nRuntime diagnosis:\n\n```json\n'+json.dumps(timing,indent=2)+'\n```\n\n')
        f.write('The raw current callback projection is about110 minutes, and both unchanged controls are also over twice as slow as their earlier clean measurements. The calibration is accepted only after AST/code, tensor-shape, unchanged-TCN-payload and two-control consistency checks. Its conservative median estimate is about52 minutes. This is not an actual Linux server timing guarantee. The original experimental ZIP and raw report remain saved. Only JSON metadata changed in the final ZIP; every executable/model byte matches the isolated-import-tested payload.\n')
    readme=ROOT/'README.md';text=readme.read_text()
    opening=f'''## Latest candidate: recurrent training, {time.strftime('%Y-%m-%d')}

The requested [submission7.zip](submission7.zip) contains the new recurrent
candidate; [submission9.zip](submission9.zip) is identical. The earlier
[TCN candidate](submission8.zip) and user-scored
[0.65298 archive](submission7_0.65298.zip) are preserved.

Upper-GRU weights train through consecutive states and combine with the new
causal convolutional model. The same 936-sequence local audit scores
{report['official']['weighted_pearson']:.6f}, versus {report['previous7']['weighted_pearson']:.6f}
for the user-scored model. The public score is unknown; **0.6650 is not verified**.
The local runtime estimate uses paired controls after a host-wide slowdown;
the Linux server runtime is unmeasured. See the
[recurrent worklog](SUBMISSION9_WORKLOG.md) for raw timing and validation.

'''
    text=text.replace('## Latest candidate: new TCN, 2026-10-21','## Previous candidate: new TCN, 2026-10-21',1)
    text=text.replace('The requested [submission7.zip](submission7.zip) now contains the new backbone\ncandidate; [submission8.zip](submission8.zip) is an identical copy.',
             'The [submission8.zip](submission8.zip) archive contains the earlier new-backbone\ncandidate.')
    if '## Latest candidate: recurrent training' not in text:text=text.replace('\n\n','\n\n'+opening,1)
    readme.write_text(text)
    print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
