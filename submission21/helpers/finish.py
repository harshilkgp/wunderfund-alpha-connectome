"""Resume the remaining workflow after the single feature producer finishes."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
import psutil

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v21_quadratic'


def state(phase,**kwargs):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs)
    p=RUN/'workflow_status.json';tmp=p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
    print(json.dumps(d),flush=True)


def main(args):
    state('waiting_for_broad_features',producer=args.prepare_pid)
    while not (RUN/'cache_complete.json').exists():
        if not psutil.pid_exists(args.prepare_pid):
            raise RuntimeError('Feature producer stopped before completion; retain its resumable checkpoint')
        time.sleep(5)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    for script in ('train.py','evaluate.py','deploy.py','report.py'):
        state('running',script=script)
        subprocess.run([sys.executable,str(ROOT/'submission21/helpers'/script)],cwd=ROOT,
                       check=True,creationflags=flags)
    state('complete',outcome=json.loads((RUN/'final_outcome.json').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-pid',type=int,required=True)
    try:main(p.parse_args())
    except BaseException as e:
        state('failed',error=repr(e));raise
