"""Record final serial timing and package metadata without changing predictions."""
from pathlib import Path
import json,hashlib,zipfile,shutil,os,datetime,ast
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v15_combined'


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    archive=ROOT/'submission15.zip';alias=ROOT/'submission7.zip';stage=ROOT/'submission15'
    outcome=json.loads((RUN/'final_outcome.json').read_text());audit=json.loads((RUN/'audit_report.json').read_text());serial=json.loads((RUN/'runtime_serial_final.json').read_text())
    assert audit['quality_gate_passed'] and outcome['standalone_verification']['bit_exact']
    conservative=max(serial['raw_callback_minutes'],serial['paired_control_callback_minutes'])+serial['cold_seconds']['selected']/60
    assert max(serial['raw_callback_minutes'],serial['paired_control_callback_minutes'])<56.5 and conservative<58.5
    serial.update(serial_no_training_or_audit_concurrency=True,conservative_callback_plus_startup_minutes=conservative,conservative_runtime_screen_passed=True)
    oldbytes=archive.read_bytes();oldsha=sha(oldbytes);assert oldsha==outcome['sha256']
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;names=z.namelist();payload={name:z.read(name) for name in names}
    assert all(Path(n).name==n and n not in ('.','..') for n in names)
    executable=[n for n in names if n.endswith(('.py','.npz'))]
    manifest={name:sha(payload[name]) for name in executable}
    for name in executable:
        assert (stage/name).read_bytes()==payload[name],name
        if name.endswith('.py'):ast.parse(payload[name].decode(),feature_version=(3,11))
    backup=ROOT/'submission15_before_final_timing.zip'
    if not backup.exists():shutil.copy2(archive,backup)
    assert sha(backup.read_bytes())==oldsha
    (RUN/'final_outcome_before_final_timing.json').write_text(json.dumps(outcome,indent=2))
    (RUN/'runtime_serial_final.json').write_text(json.dumps(serial,indent=2))
    metadata=json.loads(payload['MODEL.json']);metadata['runtime_during_other_verification']=metadata['runtime'];metadata['runtime']=serial
    metadata['final_packaging']=dict(executable_payload_unchanged=True,fresh_process_verified_source_archive_sha256=oldsha,executable_payload_sha256=manifest,
      note='Only metadata was updated after the fresh Python-I20k-row verification. Every executable and weight byte is identical to the verified archive.')
    verification=json.loads(payload['verification.json']);verification['runtime_during_other_verification']=verification['runtime'];verification['runtime']=serial
    verification['standalone_verification']=outcome['standalone_verification'];verification['standalone_source_archive_sha256']=oldsha;verification['executable_payload_sha256']=manifest
    payload['MODEL.json']=json.dumps(metadata,indent=2).encode();payload['verification.json']=json.dumps(verification,indent=2).encode()
    for name in ('MODEL.json','verification.json'):(stage/name).write_bytes(payload[name])
    temporary=ROOT/'submission15_final_tmp.zip'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in names:z.writestr(name,payload[name])
    assert temporary.stat().st_size<20_000_000
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        assert {n:sha(z.read(n)) for n in executable}==manifest
    os.replace(temporary,archive);temporary_alias=ROOT/'submission7_final_tmp.zip';shutil.copy2(archive,temporary_alias);os.replace(temporary_alias,alias)
    digest=sha(archive.read_bytes());assert sha(alias.read_bytes())==digest
    baseline=ROOT/'submission7_0.65484.zip';assert sha(baseline.read_bytes())=='764332764571e0fb1abf739177a0534b67a24eb0a61bee2eebbb701b1d8d06e3'
    outcome.update(bytes=archive.stat().st_size,sha256=digest,local_runtime_screen_passed=True,runtime_final_serial=serial,
      standalone_verification_source_archive_sha256=oldsha,executable_payload_unchanged_since_standalone_verification=True,executable_payload_sha256=manifest)
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2))
    results_path=ROOT/'runs/public_results.json';results=json.loads(results_path.read_text());now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    results['current_submission7_zip']=dict(version='submission15',sha256=digest,public_score=None,local_audit=audit['official']['weighted_pearson'],
      local_every20=audit['every20']['weighted_pearson'],known_public_baseline=.65484,known_public_baseline_archive=baseline.name,requested_public_score_verified=False)
    results.setdefault('unscored_candidates',{})['submission15']=dict(archive=archive.name,selected_alias=alias.name,sha256=digest,public_score=None,
      local_audit=audit['official']['weighted_pearson'],local_every20=audit['every20']['weighted_pearson'],quality_gate_passed=True,local_runtime_screen_passed=True)
    results['archive_note']='submission7.zip now contains the unscored combined model15. User-reported public9 score0.65484 is preserved in submission7_0.65484.zip. The public0.67target remains unverified.'
    results['artifact_updated_utc']=now;results['new_requested_public_score']=.67;results_path.write_text(json.dumps(results,indent=2))
    worklog=f'''# Combined candidate15, final archive submission7.zip

The new [submission7.zip](submission7.zip) is identical to [submission15.zip](submission15.zip).
It is {archive.stat().st_size:,}bytes. SHA256: `{digest}`.
The user-reported public0.65484model is preserved in [submission7_0.65484.zip](submission7_0.65484.zip).
The new model has not been uploaded here. Its public score and the requested0.67threshold are unverified.

The forecast combines the jointly trained GRU/CNN prior with an independent spectral memory and an every-event nonlinear current-feature head. Only one GRU pair runs at inference. The added correction depends on spectral memory and current inputs, so it can be added to the jointly trained prior without evaluating the earlier public9GRU again.

The independent encoder has96channels, four gated layers and eight stable complex modes, updated every8events. Its causal features and the new nonlinear head update everyevent. The head uses568current features,96held memory features, a32unit current path,16unit memory/product paths and a64to16to2 mixed readout. Fixed feature normalization is folded into the exported matrices.

The fixed encoder trained on9,546original-fit sequences for two full passes, excluding1,061original holdout groups. The new head fits644,096seeded rows from640original-fit and469validation-fit sequences (%4==0), with complete causal20k contexts. Input normalization uses only the640original-fit groups. MSE and a correlation-gradient affine target were compared over eight passes each; selection chose the fifth-pass EMA of the latter. Joint-GRU training uses the same fitting groups with own-state burn-in and consecutive BPTT windows. Only supplied train/valid labels and provided/trained weights were used.

Selection used all468validation sequences with group%4==2. Joint-prior and fast-head states were frozen before their combined comparison. Target0uses correction strength0.5, output scale0.5and power0.85; target1uses strength0.25,scale1and power1. The scoring mask is used only for loss/evaluation weights and never enters predictions. Sequence IDs only reset state. The936odd-sequence comparison followed frozen settings. These validation data have been examined in earlier experiments, so they are not a fresh hidden test.

| Model | Local official WP | Every20 WP |
|---|---:|---:|
| Public-scored9, known public0.65484 | 0.67993453 | 0.50484210 |
| Jointly trained11 | 0.68015965 | 0.50581679 |
| Fast spectral/current head14 | 0.68035369 | 0.50562554 |
| Combined15 | 0.68058786 | 0.50642397 |

The combined gain over public9 is0.00065332official and0.00158187every20. A2,000draw paired sequence bootstrap gives a95%official gain interval of[0.00023797,0.00106591]. Its point score also improves on14; the corresponding interval[-0.00003631,0.00048861]crosseszero. Neither local scores nor these intervals establish the hidden/public score.

Independent Torch/ORT comparisons cover80,000streaming rows over four complete sequences. Maximum output error is0.0000122and target metric differences are below0.00000006. Reset repeatability is bit exact. Perturbing a future suffix preserves current causal features and both prior forecasts exactly; tiny FFT-reference memory differences yield at most0.00000012prefix prediction difference. A fresh Python-I interpreter loaded only extracted ZIP modules and matched all20,000comparison rows bit for bit. Every executable/weight byte in the final ZIP is unchanged from that isolation-tested payload; the final repack only adds serial timing metadata.

The final timing run followed completion of all other experiment workers. On one logical CPU, one BLAS thread and denormal flushing disabled, median callback time is{serial['median_us']['selected']:.3f}microseconds/row, projecting to{serial['raw_callback_minutes']:.2f}minutes for39.4million rows; cold initialization/JIT took{serial['cold_seconds']['selected']:.2f}seconds. The conservative historical paired-control estimate including startup is{conservative:.2f}minutes. Both estimates pass the local budget. These are Windows measurements; actual Linux scoring and data loading are unmeasured. All raw repetitions and the earlier overlapping-work measurements remain in the reports.

The internal spectral engine omits its unused original scalar readout. Its recurrence enables only contraction and reassociation for vector arithmetic; no approximate-function/reciprocal or ignore-NaN/infinity flags are enabled. The final optimized implementation passed the independent80k-row and isolated-ZIP checks. Runtime dependencies areNumPy,SciPy forNumbaBLAS support,Numba andthreadpoolctl; no Torch,ONNX orLightGBM inference dependency is shipped. Python3.11syntax was checked; local execution usedPython3.12.

The archive is flat, below20MB,CRC-checked,offline,and uses bounded sequence state. See [audit report](runs/v15_combined/audit_report.json), [serial timing](runs/v15_combined/runtime_serial_final.json), [verification](submission15/verification.json) and [final outcome](runs/v15_combined/final_outcome.json). Development code is under submission15/helpers and is excluded from the upload.

Earlier alternatives were retained in their run folders: independent spectral-only stacking and latent readout12failed selection; joint11alone had an official gain interval crossingzero; boosted corrections13failed selection and its selected calibration decreased the odd-group official score. Their results were not presented as improved submissions.
'''
    (ROOT/'SUBMISSION15_WORKLOG.md').write_text(worklog,encoding='utf-8')
    readme_path=ROOT/'README.md';old=readme_path.read_text(encoding='utf-8');marker='## Previous candidate: new TCN, 2026-10-21';rest=old[old.index(marker):] if marker in old else old
    opening=f'''# Alfa Connectome: ML competition by Wunder Fund

## Current submission, 2026-10-22

[submission7.zip](submission7.zip) contains the new combined model15 and is identical to [submission15.zip](submission15.zip). It combines a jointly trained GRU/CNN prior, independent spectral memory and an every-event nonlinear current-feature correction. The ZIP is{archive.stat().st_size/1_000_000:.2f}MBand runs one GRU pair.

The936-sequence local audit improved from0.679935to0.680588; regularly spaced-row WP improved from0.504842to0.506424. The public score is unknown: the requested0.67leaderboard target is not verified. The user-reported0.65484baseline is preserved as [submission7_0.65484.zip](submission7_0.65484.zip).

The final payload passed80kstream/reference rows, causal-prefix and reset checks,Python3.11syntax,CRC,size checks and a fresh-process20kZIP extraction test. Final one-CPU callback timing projects to{serial['raw_callback_minutes']:.2f}minutes plus startup; the conservative paired estimate including startup is{conservative:.2f}minutes. Linux platform timing remains unmeasured.

See [the full worklog](SUBMISSION15_WORKLOG.md) for splits, exact uncertainty, runtime and reproduction sources. Runtime sources are in submission15/; submission7/contains historical development files and is not the source of the new ZIP.

## Previous candidate: recurrent model9, 2026-10-22

[submission9.zip](submission9.zip) is the public-scored0.65484baseline. It fine-tunes the upper GRU and combines it with the causal CNN. Its local audit is0.679935. This payload remains in the named baseline backup above.

'''
    readme_path.write_text(opening+rest,encoding='utf-8')
    active_path=ROOT/'runs/ACTIVE_EXPERIMENTS.md';history=active_path.read_text(encoding='utf-8');notice=f'''# COMPLETED: new combined15 saved as submission7.zip

All training, audits, verification, CPU timing and packaging are COMPLETE. No experiment worker needs resuming. Active command sessions from earlier notes have finished. Do not restart old workflows.

Final archive{archive.stat().st_size}bytes; SHA256{digest}. submission7.zip and submission15.zip are identical. Public scoreNULL; requested0.67not verified. Public9baseline0.65484retained with SHA764332764571e0fb1abf739177a0534b67a24eb0a61bee2eebbb701b1d8d06e3.

Local15audit0.6805878558 versus9's0.6799345345, every200.5064239681 versus0.5048420972. All positive quality gates passed. Final serial callback{serial['raw_callback_minutes']:.2f}minutes; conservative paired+startup{conservative:.2f}minutes. Fresh-I20k isolation bitexact;80k independent reference checks passed. Executable/weights unchanged in final metadata-only repack.

See SUBMISSION15_WORKLOG.md and runs/v15_combined/final_outcome.json. The detailed operational entries below are historical.

'''
    active_path.write_text(notice+history,encoding='utf-8')
    with (ROOT/'NEW_APPROACHES_WORKLOG.md').open('a',encoding='utf-8') as f:f.write(f'\n\nFinal result: combined15 passed frozen quality, numerical, runtime and standalone-ZIP checks. Local WP0.68058786versus0.67993453for public9; every200.50642397versus0.50484210. Final artifact is submission7.zip, SHA256{digest}. Public0.67is unverified. See SUBMISSION15_WORKLOG.md for the full result and exact uncertainty.\n')
    print(json.dumps(dict(selected_archive=str(alias),bytes=archive.stat().st_size,sha256=digest,local_audit=audit['official']['weighted_pearson'],known_public_baseline=.65484,public_score=None,requested_score_verified=False,executable_payload_unchanged=True),indent=2),flush=True)


if __name__=='__main__':main()
