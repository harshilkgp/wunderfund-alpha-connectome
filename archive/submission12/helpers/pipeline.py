"""Fresh processes bound memory across fit, selection, audit and deployment."""
from pathlib import Path
import os,sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v12_latent'


def main():
    import msvcrt
    RUN.mkdir(exist_ok=True,parents=True);handle=(RUN/'pipeline.lock').open('a+b');handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Latent pipeline already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    for script in ('probe.py','prepare.py','train.py','evaluate.py','deploy.py'):
        event=dict(script=script,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        (RUN/'pipeline_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
        with (RUN/'pipeline.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,str(ROOT/'submission12/helpers'/script)],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:sys.exit(result.returncode)


if __name__=='__main__':main()
