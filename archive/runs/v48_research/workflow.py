"""Resume completed stages and stop immediately on a failed required check."""
from pathlib import Path
import sys,json,time,subprocess,hashlib,os,msvcrt

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
STAGE=ROOT/'submission48'


def write(value):
    value.update(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    tmp=RUN/'workflow_status.tmp.json';tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    os.replace(tmp,RUN/'workflow_status.json')
    print(json.dumps(value),flush=True)


def present(*names):return all((RUN/name).exists() for name in names)


def runtime_passed():
    if not present('runtime.json','stream_verification.json','runtime_manifest.json'):return False
    runtime=json.loads((RUN/'runtime.json').read_text());proof=json.loads((RUN/'stream_verification.json').read_text())
    manifest=json.loads((RUN/'runtime_manifest.json').read_text())
    signature=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
    return runtime['local_runtime_screen_passed'] and runtime.get('payload_fingerprint')==proof.get('payload_fingerprint')==signature


def native_passed():
    if not present('native_audit_report.json','runtime_manifest.json'):return False
    report=json.loads((RUN/'native_audit_report.json').read_text())
    manifest=json.loads((RUN/'runtime_manifest.json').read_text())
    signature=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
    return report['quality_gate_passed'] and report['payload_fingerprint']==signature


def packaged():
    if not present('final_outcome.json'):return False
    result=json.loads((RUN/'final_outcome.json').read_text());archive=ROOT/result['archive']
    return archive.exists() and result['isolated']['bit_exact'] and hashlib.sha256(archive.read_bytes()).hexdigest()==result['sha256']


def run(stage,script,*arguments,done=None):
    if done is not None and done():
        write(dict(stage=stage,state='already_complete'));return
    command=[sys.executable,'-u',str(RUN/script),*arguments]
    write(dict(stage=stage,state='running',command=command))
    with (RUN/'workflow.log').open('a',encoding='utf-8') as log:
        log.write('\n'+json.dumps(dict(stage=stage,command=command))+'\n');log.flush()
        result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:
        write(dict(stage=stage,state='failed',exit_code=result.returncode,log='runs/v48_research/workflow.log'))
        raise SystemExit(result.returncode)
    write(dict(stage=stage,state='complete'))


def main():
    run('distilled_selection','evaluate_routes.py','--phase','distilled',done=lambda:present('distilled_selection.json'))
    run('confirmed_head_control','train_root_control.py',done=lambda:present('root_control/forest_hidden_complete.json','root_control/forest_innovation_complete.json'))
    run('adapted_head_corrections','forest.py','--stage','train',done=lambda:present('forest_hidden_complete.json','forest_innovation_complete.json'))
    run('freeze_one_candidate','forest.py','--stage','select',done=lambda:present('frozen_selection.json'))
    run('offline_audit_and_holdout','audit.py','--stage','all',done=lambda:present('audit_report.json','original_holdout_report.json'))
    run('export_payload','export.py',done=lambda:present('runtime_manifest.json'))
    manifest=json.loads((RUN/'runtime_manifest.json').read_text())
    for name,digest in manifest['hashes'].items():
        assert hashlib.sha256((STAGE/name).read_bytes()).hexdigest()==digest,(name,'Exported payload changed')
    run('independent_references','reference.py',done=lambda:present(*(f'independent_{g}.npz' for g in (1,2,101,1001))))
    code="import pathlib,sys; p=pathlib.Path(sys.argv[1]); fs=list(p.glob('*.py')); [compile(f.read_text(),str(f),'exec') for f in fs]; print('Actual Python3.11 payload compilation passed:',len(fs),'modules')"
    subprocess.run(['py','-3.11','-c',code,str(STAGE)],cwd=ROOT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    run('stream_verification_and_runtime','verify.py',done=runtime_passed)
    if json.loads((RUN/'deployment_decision.json').read_text())['use_new_model']:
        run('full_native_audit','native_audit.py',done=native_passed)
    else:write(dict(stage='full_native_audit',state='not_required_for_unchanged_confirmed_model'))
    run('one_zip_and_isolation','package.py',done=packaged)
    run('final_report_and_ledger','finalize.py')
    write(dict(stage='all',state='complete',archive='submission48.zip'))


if __name__=='__main__':
    lock=(RUN/'workflow.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit('An existing submission48 workflow is already running')
    try:main()
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
