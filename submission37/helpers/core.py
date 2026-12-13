"""Preserve model36 weights; accelerate all scalar activations with cubic tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission36.helpers.core import *
SOURCE=RUN;RUN=ROOT/'runs/v37_lookup_runtime';RUN.mkdir(exist_ok=True)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_name(f'status.{os.getpid()}.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)
