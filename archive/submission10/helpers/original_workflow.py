"""Checkpointed spectral pilot then full training while independent selection runs."""
from pathlib import Path
import os,sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v10_spectral'


def main():
    import msvcrt
    RUN.mkdir(exist_ok=True,parents=True);handle=(RUN/'original_workflow.lock').open('a+b');handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Original spectral workflow already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    for args in (['--max-new-sequences','512'],[]):
        print(json.dumps(dict(phase='spectral_original_workflow',args=args)),flush=True)
        with (RUN/'original_workflow.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,str(ROOT/'submission10/helpers/train.py'),*args],cwd=str(ROOT),
              stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:sys.exit(result.returncode)


if __name__=='__main__':main()
