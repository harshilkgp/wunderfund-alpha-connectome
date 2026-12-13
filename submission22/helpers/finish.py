"""Resume the remaining workflow after the single feature producer finishes."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
import psutil
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v22_state_residual'


def state(phase,**kwargs):
    d=dict(phase=phase,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs)
    p=RUN/'workflow_status.json';tmp=p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(d,indent=2))
    for attempt in range(30):
        try:os.replace(tmp,p);break
        except PermissionError:time.sleep(.05*(1+attempt%4))
    print(json.dumps(d),flush=True)


def main(args):
    state('waiting_for_all_fit_features',producer=args.prepare_pid)
    marker=RUN/'fit_cache_complete.json'
    if marker.exists() and not (RUN/'cache_complete.json').exists():
        value=json.loads(marker.read_text());value['producer_pid']=args.prepare_pid
        tmp=marker.with_suffix('.tmp.json');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,marker)
    while not marker.exists() and not (RUN/'cache_complete.json').exists():
        if not psutil.pid_exists(args.prepare_pid):
            raise RuntimeError('Feature producer stopped before completion; retain its resumable checkpoint')
        status=RUN/'status.json'
        if status.exists():
            d=json.loads(status.read_text())
            plan=json.loads((RUN/'cache_plan.json').read_text())
            fit_groups=sum(r['role']=='fit' for r in plan['records'])
            if d.get('phase')=='broad_state_features' and d.get('groups',0)>=fit_groups:
                with np.load(RUN/'cache_progress.npz') as z:
                    done=int(z['completed']);total=z['sum'].copy();square=z['square'].copy();count=int(z['count']);fingerprint=str(z['fingerprint'].item())
                assert done>=fit_groups and count==plan['original_fit_rows']
                mean=total/count;floor=np.r_[np.full(256,.05),np.full(2,.1)]
                std=np.sqrt(np.maximum(square/count-mean*mean,floor**2))
                with np.load(ROOT/'runs/v21_quadratic/normalizer.npz') as z:
                    mean=np.r_[z['mean'],mean];std=np.r_[z['std'],std]
                tmp=RUN/'fit_normalizer.tmp.npz'
                np.savez(tmp,mean=mean.astype(np.float32),std=std.astype(np.float32),rows=np.asarray(count))
                os.replace(tmp,RUN/'fit_normalizer.npz')
                value=dict(fit_groups=fit_groups,fit_rows=plan['fit_rows'],original_rows=count,
                           completed_groups_at_publication=done,fingerprint=fingerprint,producer_pid=args.prepare_pid)
                tmp=marker.with_suffix('.tmp.json');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,marker)
                state('all_fit_rows_ready_holdout_continues',**value)
                break
        time.sleep(5)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    for script in ('train.py','evaluate.py','deploy.py','report.py'):
        if script in ('train.py','evaluate.py') and not (RUN/'cache_complete.json').exists():
            minimum=4.5e9 if script=='train.py' else 3.2e9
            if psutil.virtual_memory().available<minimum:
                state('waiting_for_memory_or_holdout_completion',script=script,minimum_available_bytes=minimum)
            while not (RUN/'cache_complete.json').exists() and psutil.virtual_memory().available<minimum:
                if not psutil.pid_exists(args.prepare_pid):raise RuntimeError('Feature producer stopped before completion')
                time.sleep(5)
        if script=='deploy.py':
            state('waiting_for_complete_holdout_cache')
            while not (RUN/'cache_complete.json').exists():
                if not psutil.pid_exists(args.prepare_pid):raise RuntimeError('Feature producer stopped before complete cache')
                time.sleep(5)
        state('running',script=script)
        subprocess.run([sys.executable,str(ROOT/'submission22/helpers'/script)],cwd=ROOT,
                       check=True,creationflags=flags)
    state('complete',outcome=json.loads((RUN/'final_outcome.json').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-pid',type=int,required=True)
    try:main(p.parse_args())
    except BaseException as e:
        state('failed',error=repr(e));raise
