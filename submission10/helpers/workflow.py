"""Sequential experiment orchestration without concurrent heavy Python models."""
from pathlib import Path
import os,sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v10_spectral';JOINT=ROOT/'runs/v11_joint'


def main():
    RUN.mkdir(parents=True,exist_ok=True);handle=(RUN/'workflow.lock').open('a+b');handle.seek(0)
    try:
        import msvcrt
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Model workflow already running.',flush=True);return
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    print('Waiting for complete joint-training pass4.',flush=True)
    while not (JOINT/'epoch_4.pt').exists():time.sleep(15)
    stages=[('submission11/helpers/evaluate.py',[]),('submission11/helpers/deploy.py',[]),
            ('submission10/helpers/train.py',['--max-new-sequences','512']),('submission10/helpers/train.py',[])]
    for script,args in stages:
        stage=dict(script=script,args=args,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        (RUN/'workflow_status.json').write_text(json.dumps(stage,indent=2));print(json.dumps(stage),flush=True)
        with (RUN/'workflow.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,str(ROOT/script),*args],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:print('Workflow stage failed',script,result.returncode,flush=True);sys.exit(result.returncode)
    print('Spectral original-data training complete; adaptation/selection pending.',flush=True)


if __name__=='__main__':main()
