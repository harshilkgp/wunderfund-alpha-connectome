"""Create the single final archive only after all required checks pass."""
from common import *
from verify import check_manifest,STAGE
import zipfile,subprocess,ast


def package():
    manifest=check_manifest()
    runtime=json.loads((RUN/'runtime.json').read_text())
    assert runtime['local_runtime_screen_passed']
    proof=json.loads((RUN/'stream_verification.json').read_text())
    fingerprint=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
    assert proof['payload_fingerprint']==runtime['payload_fingerprint']==fingerprint
    decision=json.loads((RUN/'deployment_decision.json').read_text())
    if decision['use_new_model']:
        native=json.loads((RUN/'native_audit_report.json').read_text())
        assert native['quality_gate_passed'] and native['full_context_rows']==18720000
    else:native=None
    metadata=json.loads((STAGE/'MODEL.json').read_text())
    metadata.update(runtime=runtime,native_audit=native,
        original_holdout=json.loads((RUN/'original_holdout_report.json').read_text()))
    write(STAGE/'MODEL.json',metadata)
    proof.update(runtime=runtime,native_audit=native)
    write(STAGE/'verification.json',proof)
    (STAGE/'RESEARCH.md').write_text((RUN/'RESEARCH.md').read_text(),encoding='utf-8')
    files=manifest['files']+['MODEL.json','verification.json','ATTRIBUTION.md','RESEARCH.md']
    assert len(files)==len(set(files))
    for name in files:
        assert Path(name).name==name and (STAGE/name).is_file()
        if name.endswith('.py'):ast.parse((STAGE/name).read_text(),feature_version=(3,11))
    archive=ROOT/'submission48.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in files:z.write(STAGE/name,name)
    assert archive.stat().st_size<20_000_000
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    isolated=RUN/('isolated_'+digest[:12]);isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert 'solution.py' in z.namelist() and len(z.namelist())==len(files)
        z.extractall(isolated)
    report=RUN/'isolation_report.json'
    subprocess.run([sys.executable,'-I',str(RUN/'verify_isolated.py'),str(isolated),str(RUN/'isolation_inputs.npz'),str(report)],
        cwd=isolated,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    prior=json.loads((RUN/'prior_archives.json').read_text())
    for name,sha in prior.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,(name,'Prior archive changed')
    current={p.name for p in ROOT.glob('*.zip')}
    assert current-set(prior)=={'submission48.zip'},'More than one new ZIP exists'
    outcome=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=digest,
        exactly_one_new_zip=True,previous_archives_unchanged=len(prior),zip_crc='passed',python311_syntax='passed',
        local_runtime_screen_passed=True,independent_streaming_rows=80000,
        native_audit_rows=native['full_context_rows'] if native else 0,
        isolated=json.loads(report.read_text()),decision=decision,public_score=None)
    write(RUN/'final_outcome.json',outcome);event('single_archive_verified',**outcome)


if __name__=='__main__':
    setup(1);package()
