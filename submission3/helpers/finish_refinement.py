"""Complete the authorized local experiment if the chat session pauses.

Only manages training processes in this project; never submits externally.
"""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import psutil

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/refinement_v3'
status_path=RUN/'completion_status.json'
log=(RUN/'completion.log').open('a',buffering=1)

def status(stage,**extra):
    value={'stage':stage,'unix_time':time.time(),**extra}
    status_path.write_text(json.dumps(value,indent=2))
    print(json.dumps(value),flush=True)

def complete(path):
    try: return json.loads(path.read_text()).get('all_training_sequences',False)
    except (FileNotFoundError,json.JSONDecodeError): return False

def find_owned(script):
    found=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        try:
            if p.pid!=psutil.Process().pid and p.info['name']=='python.exe' and any(
                    script in value for value in (p.info['cmdline'] or [])) and Path(p.cwd()).resolve()==ROOT:
                found.append(p)
        except (psutil.AccessDenied,psutil.NoSuchProcess): pass
    if len(found)>1: raise RuntimeError(f'Multiple writers found for {script}')
    return found[0] if found else None

def launch(script,*args):
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve().parent/script),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    psutil.Process(child.pid).cpu_affinity([0,2,4,6,8,10])
    return child

def run(script,*args):
    status('running_'+Path(script).stem)
    child=launch(script,*args)
    code=child.wait()
    if code: raise RuntimeError(f'{script} failed with exit code {code}; see completion.log')

try:
    status('waiting_for_full_training')
    boosted=False
    restarts={'refine_train.py':0,'uncompressed_readout.py':0}
    last_status=0.
    while True:
        head_done=complete(RUN/'training_coverage.json')
        linear_done=complete(ROOT/'runs/uncompressed_v3/training_coverage.json')
        if head_done and linear_done: break
        if not head_done and find_owned('refine_train.py') is None:
            restarts['refine_train.py']+=1
            if restarts['refine_train.py']>2: raise RuntimeError('Repeated nonlinear training failure')
            launch('refine_train.py','--workers','2','--threads','2','--head-only')
        if not linear_done:
            process=find_owned('uncompressed_readout.py')
            if head_done and not boosted:
                if process is not None:
                    # Only this verified project-owned process is interrupted.
                    process.terminate()
                    process.wait(timeout=20)
                launch('uncompressed_readout.py','--workers','4')
                boosted=True
                status('finishing_uncompressed_training_with_four_workers')
            elif process is None:
                restarts['uncompressed_readout.py']+=1
                if restarts['uncompressed_readout.py']>2: raise RuntimeError('Repeated linear training failure')
                launch('uncompressed_readout.py','--workers','4' if head_done else '2')
        if time.time()-last_status>60:
            status('training',nonlinear_complete=head_done,uncompressed_complete=linear_done)
            last_status=time.time()
        time.sleep(10)
    # Completed training processes have no further model changes to make.
    run('refine_evaluate.py','--workers','3','--head-only','--linear')
    run('package_refinement.py')
    run('verify_submission_zip.py')
    status('complete',submission=str(ROOT/'submission.zip'),
           summary=str(RUN/'final_summary.json'))
except Exception as error:
    traceback.print_exc(file=log)
    status('failed',error=str(error),log=str(RUN/'completion.log'))
    raise
finally:
    log.close()
