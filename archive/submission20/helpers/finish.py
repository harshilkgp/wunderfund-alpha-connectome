"""Wait for the existing evaluator, then deploy and choose the validated archive."""
from pathlib import Path
import sys,time,json,subprocess,psutil,os
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v20_distilled'
pid=int(sys.argv[1])
while psutil.pid_exists(pid):
    try:
        process=psutil.Process(pid)
        if 'submission20' not in ' '.join(process.cmdline()) or 'evaluate.py' not in ' '.join(process.cmdline()):break
    except (psutil.NoSuchProcess,psutil.AccessDenied):break
    time.sleep(2)
assert (RUN/'frozen_selection.json').exists(),'Selection did not finish'
assert (RUN/'audit_report.json').exists() or (RUN/'final_outcome.json').exists(),'Evaluation stopped before completion'
for script in ('submission20/helpers/deploy.py','submission17/helpers/finalize_choice.py'):
    (RUN/'workflow_status.json').write_text(json.dumps(dict(phase='running',script=script,pid=os.getpid()),indent=2))
    subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
(RUN/'workflow_status.json').write_text(json.dumps(dict(phase='complete'),indent=2))
