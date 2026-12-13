"""Resume only final readout/selection/audit/deploy; adaptation already complete."""
from pathlib import Path
import os,sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v10_spectral'


def main():
    import msvcrt
    handle=(RUN/'final_workflow.lock').open('a+b');handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Final workflow already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    for script in ('evaluate.py','deploy.py'):
        stage=dict(script=script,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        (RUN/'finish_workflow_status.json').write_text(json.dumps(stage,indent=2));print(json.dumps(stage),flush=True)
        with (RUN/'finish_workflow.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,str(ROOT/'submission10/helpers'/script)],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:sys.exit(result.returncode)


if __name__=='__main__':main()
