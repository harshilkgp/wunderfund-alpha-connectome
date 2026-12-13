"""Wait for original spectral training, then finish disjoint fit/select/audit/export."""
from pathlib import Path
import os,sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v10_spectral'


def main():
    RUN.mkdir(parents=True,exist_ok=True);handle=(RUN/'finish_workflow.lock').open('a+b');handle.seek(0)
    import msvcrt
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Spectral finishing workflow already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    print('Waiting for original spectral training completion.',flush=True)
    while True:
        path=RUN/'status.json'
        if path.exists():
            try:
                status=json.loads(path.read_text())
                if status['phase']=='training_complete' and (RUN/'epoch_2.pt').exists():break
            except (json.JSONDecodeError,KeyError,PermissionError):pass
        time.sleep(15)
    time.sleep(3)
    for script in ('adapt.py','evaluate.py','deploy.py'):
        stage=dict(script=script,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        (RUN/'finish_workflow_status.json').write_text(json.dumps(stage,indent=2));print(json.dumps(stage),flush=True)
        with (RUN/'finish_workflow.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,str(ROOT/'submission10/helpers'/script)],cwd=str(ROOT),
              stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:print('Spectral finishing stage failed',script,result.returncode,flush=True);sys.exit(result.returncode)
    print('Spectral candidate fully evaluated and packaged according to gates.',flush=True)


if __name__=='__main__':main()
