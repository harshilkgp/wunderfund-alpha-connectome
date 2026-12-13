"""Sequential fast spectral head preparation, fitting, frozen audit and ZIP."""
from pathlib import Path
import os,sys,json,time,subprocess,msvcrt
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v14_fast_head';RUN.mkdir(exist_ok=True,parents=True)


def main():
    handle=(RUN/'workflow.lock').open('a+b');handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Fast-head workflow already active',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    for script in ('prepare.py','train.py','evaluate.py','deploy.py'):
        stage=dict(script=script,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(RUN/'workflow_status.json').write_text(json.dumps(stage,indent=2));print(json.dumps(stage),flush=True)
        with (RUN/'workflow.log').open('a',buffering=1) as log:
            subprocess.run([sys.executable,str(ROOT/'submission14/helpers'/script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


if __name__=='__main__':main()
