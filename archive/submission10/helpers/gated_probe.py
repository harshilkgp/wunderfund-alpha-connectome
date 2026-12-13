"""Test linear/gated streaming blend against independent matrix features."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np,json
from threadpoolctl import threadpool_limits
from submission10.helpers.stacking import design,combine,joint_combine


def main():
    threadpool_limits(limits=1);rng=np.random.default_rng(100410);n=4096
    x=rng.normal(size=(n,112)).astype(np.float32)*2;x[::11,104:]=-6
    base=rng.normal(size=(n,2)).astype(np.float32);spectral=rng.normal(size=(n,2)).astype(np.float32);cnn=rng.normal(size=(n,2)).astype(np.float32)
    mean=rng.normal(size=8).astype(np.float32);std=np.exp(rng.normal(size=8)).astype(np.float32)
    bias=np.array([.02,-.03],np.float32);scales=np.array([.75,.5],np.float32);powers=np.array([.85,1.15],np.float32);records=[]
    for gated,joint in ((False,False),(True,False),(False,True),(True,True)):
        f=design(base,spectral,x[:,104:112],mean,std,gated,cnn=cnn if joint else None);coef=(rng.normal(size=(2,f.shape[1]))*.1).astype(np.float32)
        raw=f@coef.T+bias;expected=np.sign(raw)*abs(raw)**powers*scales;actual=np.empty((n,2),np.float32)
        flag=np.array([gated],np.int8)
        for j in range(n):
            if joint:joint_combine(base[j],cnn[j],spectral[j],x[j],coef,bias,scales,powers,mean,std,flag,actual[j])
            else:combine(base[j],spectral[j],x[j],coef,bias,scales,powers,mean,std,flag,actual[j])
        error=float(abs(expected-actual).max());assert error<2e-5,error
        records.append(dict(gated=gated,joint_three_experts=joint,features=f.shape[1],rows=n,max_error=error))
    path=ROOT/'runs/v10_spectral/gated_probe.json';path.write_text(json.dumps(records,indent=2));print(json.dumps(records),flush=True)


if __name__=='__main__':main()
