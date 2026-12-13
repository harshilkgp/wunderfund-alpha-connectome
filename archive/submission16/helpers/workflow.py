"""Run sequentially after the resumable fit-feature cache has completed."""
from pathlib import Path
import sys,subprocess,json,os,time
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v16_conditional'
assert (RUN/'cache_complete.json').exists(),'Prepare cache first; do not overlap cache writers'
for script in ('train.py','evaluate.py','deploy.py'):
    p=RUN/'workflow_status.json';p.write_text(json.dumps(dict(script=script,pid=os.getpid(),phase='running',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2))
    subprocess.run([sys.executable,str(ROOT/'submission16/helpers'/script)],cwd=ROOT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
p.write_text(json.dumps(dict(phase='complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2))
