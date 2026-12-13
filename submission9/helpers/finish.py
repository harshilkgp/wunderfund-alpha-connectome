"""Wait without importing training frameworks, then evaluate in a fresh process."""
from pathlib import Path
import os,json,time,subprocess,sys
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v9_recurrent'


def main():
    RUN.mkdir(exist_ok=True,parents=True)
    handle=(RUN/'finish.lock').open('a+b');handle.seek(0)
    try:
        import msvcrt
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        print('A completion worker is already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    print('Waiting for the completed second recurrent-training pass.',flush=True)
    while not (RUN/'epoch_2.pt').exists():time.sleep(15)
    with (RUN/'finish.log').open('a',buffering=1) as log:
        result=subprocess.run([sys.executable,str(ROOT/'submission9/helpers/evaluate.py')],
                  cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    print('Evaluation exit code:',result.returncode,flush=True)
    if result.returncode:sys.exit(result.returncode)
    with (RUN/'finish.log').open('a',buffering=1) as log:
        result=subprocess.run([sys.executable,str(ROOT/'submission9/helpers/deploy.py')],
                  cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    print('Deployment checks exit code:',result.returncode,flush=True)
    if result.returncode:sys.exit(result.returncode)


if __name__=='__main__':main()
