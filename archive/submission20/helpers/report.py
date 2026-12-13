"""Write final human-readable artifact notes without changing verified ZIP bytes."""
from pathlib import Path
import json,hashlib,datetime,zipfile
ROOT=Path(__file__).resolve().parents[2]


def main():
    workflow=json.loads((ROOT/'runs/v20_distilled/workflow_status.json').read_text());assert workflow['phase']=='complete'
    choice=json.loads((ROOT/'runs/v16_v17_final_choice.json').read_text());version=choice['selected_version'];folder=ROOT/'runs'/('v20_distilled' if version=='submission20' else 'v15_combined')
    archive=ROOT/choice['archive'];alias=ROOT/'submission7.zip';assert hashlib.sha256(alias.read_bytes()).hexdigest()==choice['sha256']==hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(alias) as z:assert z.testzip() is None
    runtime=json.loads((folder/('runtime_serial.json' if version=='submission20' else 'runtime_serial_final.json')).read_text());audit=json.loads((folder/'audit_report.json').read_text())
    outcome=json.loads((folder/'final_outcome.json').read_text());official=audit['official']['weighted_pearson'];alternate=audit['every20']['weighted_pearson'];minutes=runtime['conservative_callback_plus_startup_minutes']
    if version=='submission20':
        description='It adds a distilled context correction for target 1 and a learned monotonic calibration for target 0 to the joint GRU/CNN/spectral forecaster. The student uses 457 coefficients and adds no backbone.'
    else:description='The new experiments did not pass every acceptance check, so the previously verified joint GRU/CNN/spectral candidate15 remains selected.'
    date=datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    current=f'''# Alfa Connectome: ML competition by Wunder Fund

## Current submission, {date}

[submission7.zip](submission7.zip) contains **{version}** and is identical to [{archive.name}]({archive.name}). {description}

The 936-sequence local audit is **{official:.9f}**, with every20 score **{alternate:.9f}**. Public model 14 has a local audit of 0.680353695; model 15 has 0.680587856. These are supplied-validation results, not leaderboard scores. The user-reported public best is **0.65510**, preserved in [submission14_0.65510.zip](submission14_0.65510.zip). The new public score and requested 0.67 remain unverified.

The selected payload passed 80,000 stream/reference rows, reset and causality checks, Python 3.11 syntax, CRC/size checks and 20,000 predictions from an extracted ZIP in a fresh isolated process. The conservative one-CPU estimate including startup is **{minutes:.2f} minutes**; actual Linux platform I/O is unmeasured.

ZIP size: {choice['bytes']:,} bytes. SHA256: `{choice['sha256']}`.

See [model20 worklog](SUBMISSION20_WORKLOG.md) and [research/composition notes](SUBMISSION19_WORKLOG.md). Current runtime sources are in `{version}/`; the `submission7/`directory contains historical development files.
'''
    path=ROOT/'README.md';old=path.read_text(encoding='utf8');index=old.find('\n## Previous candidate:');path.write_text(current+(old[index:] if index>=0 else '\n'),encoding='utf8')
    student=json.loads((ROOT/'runs/v20_distilled/audit_report.json').read_text());student_outcome=json.loads((ROOT/'runs/v20_distilled/final_outcome.json').read_text())
    notes=f'''\n\nFinal decision: **{version}** selected by the previously saved selection ranking among candidates passing quality, runtime and isolation checks. submission7.zip is byte-identical to {archive.name}.\n\nSelected local audit: {official:.12f}; every20: {alternate:.12f}. Selected archive: {choice['bytes']:,}bytes; SHA256 `{choice['sha256']}`. Conservative one-CPU callback-plus-startup estimate: {minutes:.4f}minutes. ZIP CRC and fresh-process origins checks passed; isolated max error: {outcome['standalone_verification']['max_error']}.\n\nModel20 audit: {student['official']['weighted_pearson']:.12f}, every20 {student['every20']['weighted_pearson']:.12f}. Quality gate: {student['quality_gate_passed']}; local runtime gate: {student_outcome.get('local_runtime_screen_passed')}. The public0.67target remains unverified.\n'''
    path=ROOT/'SUBMISSION20_WORKLOG.md';s=path.read_text(encoding='utf8');s=s.replace('Status: selection/audit underway. submission7.zip remains the earlier validated candidate until all checks pass.','Status: completed; see the final decision below.');path.write_text(s+notes,encoding='utf8')
    path=ROOT/'SUBMISSION19_WORKLOG.md';s=path.read_text(encoding='utf8');s=s.replace('Status: optimized deployment verification is running. submission7.zip has not been replaced by19 yet.','Status:19passed numerical/isolation checks but exceeded the conservative runtime budget. Its prediction correction was distilled into20; see SUBMISSION20_WORKLOG.md.');s=s.replace('GRU recurrent matrix calculations and spectral recurrence are unchanged.','The small-matrix variant preserved GRU recurrence; a later experimental variant also vectorized its matrix products. Both preserve learned weights and were checked numerically, but neither met the runtime screen.');path.write_text(s,encoding='utf8')
    path=ROOT/'runs/ACTIVE_EXPERIMENTS.md';old=path.read_text(encoding='utf8');path.write_text(f'COMPLETED {date}: models 16–20 research and model 20 deployment checks finished. Selected {version}, saved in submission7.zip. Public best14=0.65510; new public0.67 remains unverified. No training/audit workers remain.\n\n'+old,encoding='utf8')
    path=ROOT/'NEW_APPROACHES_WORKLOG.md';old=path.read_text(encoding='utf8');path.write_text(old+f'\n\n2026-10-22 final: selected{version}; local audit{official:.9f}, every20{alternate:.9f}, conservative one-CPU{minutes:.2f}minutes. Public14reported0.65510 preserved. Conditional teacher, exact-metric refit, monotonic calibration and student distillation documented in SUBMISSION16/17/19/20_WORKLOG.md. Public0.67unverified.\n',encoding='utf8')
    print(json.dumps(dict(selected=version,archive=archive.name,alias=alias.name,sha256=choice['sha256'],bytes=choice['bytes'],local_audit=official,one_cpu_minutes=minutes,public_score=choice['public_score']),indent=2))


if __name__=='__main__':main()
