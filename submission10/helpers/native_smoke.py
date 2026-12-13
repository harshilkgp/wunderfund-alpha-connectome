"""Compile the native integration once; exercise4/44/6/62forecast paths."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np,json,shutil
from types import SimpleNamespace
from submission10.helpers.bundle import load
from submission10.helpers.data import RUN


def main():
    stage=RUN/'runtime_screen/control_spectral_fused'
    for name,target in (('fused_runtime.py','fused.py'),('stacking.py','stacking.py')):
        shutil.copy2(ROOT/'submission10/helpers'/name,stage/target)
    native=load(stage);generic=load(stage);generic.fused=None
    rng=np.random.default_rng(100711);x=(rng.normal(size=(256,112))*2).astype(np.float32);x[::7,104:]=-6
    checks=[]
    for count in (4,44,6,62):
        gated=count in (44,62);joint=count in (6,62)
        coef=(rng.normal(size=(2,count))*.1).astype(np.float32);bias=np.array([.02,-.01],np.float32)
        weights=(coef,bias,np.array([.75,.5],np.float32),np.array([.85,1.15],np.float32),
          rng.normal(size=8).astype(np.float32),np.exp(rng.normal(size=8)).astype(np.float32),np.array([gated],np.int8))
        native.weights=weights;native.kernel.weights=weights;generic.weights=weights;generic.joint=joint;error=0.
        for j,row in enumerate(x):
            point=SimpleNamespace(seq_ix=10000+count,step_in_seq=j,need_prediction=j>=99,state=row)
            a=native.predict(point);b=generic.predict(point)
            if j<99:assert a is None and b is None
            else:error=max(error,float(abs(a-b).max()))
        assert error<2e-5,error;check=dict(features=count,gated=gated,joint=joint,rows=len(x),max_error=error);checks.append(check);print(json.dumps(check),flush=True)
    (RUN/'native_smoke.json').write_text(json.dumps(dict(trained96channel_stride8=True,checks=checks),indent=2))


if __name__=='__main__':main()
