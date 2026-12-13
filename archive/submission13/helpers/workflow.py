"""Run cached-feature preparation, boosted training, frozen audit and packaging."""
from pathlib import Path
import os,sys,json,time,subprocess,msvcrt
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v13_boost';RUN.mkdir(exist_ok=True,parents=True)


def command(script,*args):return [sys.executable,str(ROOT/'submission13/helpers'/script),*args]


def main():
    handle=(RUN/'workflow.lock').open('a+b');handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Boosting workflow already active',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    logs=[];selection=None
    try:
        if not (RUN/'selection_cache_complete.json').exists():
            selection_log=(RUN/'selection_cache.log').open('a',buffering=1);logs.append(selection_log)
            selection=subprocess.Popen(command('prepare.py','selection'),cwd=ROOT,stdout=selection_log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for script,args in (('probe.py',()),('prepare.py',('training',)),('train.py',())):
            stage=dict(script=script,args=args,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(RUN/'workflow_status.json').write_text(json.dumps(stage,indent=2));print(json.dumps(stage),flush=True)
            with (RUN/'workflow.log').open('a',buffering=1) as log:subprocess.run(command(script,*args),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if selection is not None:assert selection.wait()==0,'Selection feature extraction failed; see selection_cache.log'
        for script in ('evaluate.py','deploy.py'):
            stage=dict(script=script,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(RUN/'workflow_status.json').write_text(json.dumps(stage,indent=2));print(json.dumps(stage),flush=True)
            with (RUN/'workflow.log').open('a',buffering=1) as log:subprocess.run(command(script),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    finally:
        if selection is not None and selection.poll() is None:
            # Windows venv launchers spawn another python process. Reap the
            # owned descendants before their launcher to prevent orphan work.
            import psutil
            try:
                for child in psutil.Process(selection.pid).children(recursive=True):
                    try:child.terminate();child.wait(10)
                    except psutil.NoSuchProcess:pass
            except psutil.NoSuchProcess:pass
            selection.terminate();selection.wait()
        for log in logs:log.close()


if __name__=='__main__':main()
