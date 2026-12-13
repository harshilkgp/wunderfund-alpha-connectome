"""Stronger regularization and simpler readouts of fixed learned factors."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission31.helpers.core import *
RUN=ROOT/'runs/v32_regularized_hidden';RUN.mkdir(parents=True,exist_ok=True)
BLENDS=(.03125,.0625,.125,.25)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False);print(json.dumps(d),flush=True)


def weights():
    names=json.loads((RUN/'training_complete.json').read_text())['names'];result={}
    for name in names:
        with np.load(RUN/f'{name}.npz') as z:result[name]={k:z[k] for k in z.files}
    return result
