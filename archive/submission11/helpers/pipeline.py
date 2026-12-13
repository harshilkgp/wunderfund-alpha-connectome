"""Fresh cache/training stages release Parquet and mmap caches between phases."""
from pathlib import Path
import sys,os,json,subprocess
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v11_joint'


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    handle=(RUN/'pipeline.lock').open('a+b');handle.seek(0)
    try:
        import msvcrt
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Joint pipeline already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    for script in ('prepare.py','train.py'):
        print('Starting',script,flush=True)
        with (RUN/'pipeline.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,str(ROOT/'submission11/helpers'/script)],cwd=str(ROOT),
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:print('Stage failed:',script,result.returncode,flush=True);sys.exit(result.returncode)
    print('Joint training complete. Selection pending.',flush=True)


if __name__=='__main__':main()
