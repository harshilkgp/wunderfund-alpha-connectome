"""Keep the validated64-unit head and reuse its trained target0 correction."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission35.helpers.core import *
PARENT=RUN;RUN=ROOT/'runs/v36_target0_reuse';RUN.mkdir(parents=True,exist_ok=True)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name(f'status.{os.getpid()}.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)
