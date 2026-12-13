"""Shared frozen components for a single-GRU combined forecaster."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from submission14.helpers.core import Encoder,Head,candidates as head_candidates,Reader
from submission8.helpers.evaluate import moments,score,calibrate
from submission14.helpers.evaluate import apply as fast_apply
from submission11.helpers.core import JointNet
from submission11.helpers.evaluate import candidates as joint_candidates,recurrent_session,numpy_head,readout
from submission12.helpers.core import Extractor
from submission12.helpers.fast_features import fixed_features_at
from concurrent.futures import ThreadPoolExecutor
RUN=ROOT/'runs/v15_combined';RUN.mkdir(parents=True,exist_ok=True)


def event(phase,**kw):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**kw)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


class Forecasters:
    def __init__(self,config):
        self.public=Extractor();states,_=joint_candidates();self.joint=JointNet();self.joint.load_state_dict(states[config['joint_state']]);self.joint.eval()
        self.session=recurrent_session(self.joint.export_grus());self.head=numpy_head(self.joint);self.calibration=config['joint_calibration'];self.pool=ThreadPoolExecutor(max_workers=1)
    def predict(self,x,rows):
        zeros=np.zeros((1,1,128),np.float32)
        def run():
            torch.set_flush_denormal(True);return self.session.run(['h0','h1'],dict(x=x[:,None],s0=zeros,s1=zeros))
        future=self.pool.submit(run);fp,public=self.public.extract(x,rows);fixed=fixed_features_at(x,rows,self.public.legacy)
        h0,h1=future.result();prior=calibrate(readout(h0[rows,0,0],h1[rows,0,0],fixed,fp[:,-2:],self.head),self.calibration)
        return prior,public


def apply(raw_head,public,prior,config):
    alpha=np.asarray([v['blend'] for v in config['targets']],np.float32)
    pred=(prior+alpha*(raw_head-public)).astype(np.float32)
    return calibrate(pred,dict(scales=[v['scale'] for v in config['targets']],powers=[v['power'] for v in config['targets']]))
