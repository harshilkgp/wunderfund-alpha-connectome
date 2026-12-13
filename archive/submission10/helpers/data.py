"""Causal multi-scale and local-volatility features for spectral memory."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.signal import lfilter
from numba import njit
from submission8.helpers.data import Reader,splits
RUN=ROOT/'runs/v10_spectral'


def normalizer():
    # Exactly the earlier original-fit-only statistics. Neither new validation
    # nor original holdout inputs/labels are used to fit feature transforms.
    with np.load(ROOT/'runs/v8_tcn/normalizer.npz') as z:return {k:z[k] for k in z.files}


def causal_ema(x,span):
    alpha=2/(span+1)
    # Convert BEFORE multiplication so initialization matches the double
    # streaming recurrence. Rounding the initial variance state to float32
    # can amplify tiny first-row errors in quiet, low-volatility features.
    out,_=lfilter([alpha],[1,-(1-alpha)],x,axis=0,
                  zi=(1-alpha)*x[:1].astype(np.float64))
    return out


def features_reference(x,norm):
    x=np.clip(x,-6,6).astype(np.float32)
    f=np.empty((len(x),568),np.float32)
    f[:,:112]=(x-norm['mean'])/norm['std']
    for i,span in enumerate((8,128,2048)):
        f[:,112+112*i:224+112*i]=(x-causal_ema(x,span))/norm['std']
    # Causal, input-only volatility adaptation; the ordinary fixed-scale
    # features remain alongside it so amplitude information is preserved.
    avg=causal_ema(x,256)
    second=causal_ema(x*x,256)
    variance=np.maximum(second-avg*avg,0)
    floor=(np.float64(.2)*norm['std'])**2
    f[:,448:560]=(x-avg)/np.sqrt(variance+floor)
    np.clip(f[:,:560],-8,8,out=f[:,:560])
    f[:,560:568]=(x[:,104:112]<-5)
    f[abs(f)<np.float32(1e-30)]=0
    assert f.shape==(len(x),568) and np.isfinite(f).all()
    return f


@njit(nogil=True)
def compiled_features(x,mean,std):
    # One contiguous pass keeps only five112-value EMA states hot in cache.
    # This is the same recurrence as deployed streaming features; no label,
    # score flag, sequence identity or future input enters the calculation.
    f=np.empty((len(x),568),np.float32);ema=np.zeros((4,112),np.float64);square=np.zeros(112,np.float64)
    for step in range(len(x)):
        for j in range(112):
            v=min(max(x[step,j],np.float32(-6)),np.float32(6))
            if step==0:
                for s in range(4):ema[s,j]=v
                square[j]=np.float64(np.float32(v*v))
            f[step,j]=min(max((v-mean[j])/std[j],np.float32(-8)),np.float32(8))
            for s in range(4):
                alpha=2./(9 if s==0 else 129 if s==1 else 2049 if s==2 else 257)
                ema[s,j]=alpha*v+(1-alpha)*ema[s,j]
                if abs(ema[s,j])<1e-100:ema[s,j]=0.
                if s<3:f[step,112+112*s+j]=min(max((v-ema[s,j])/std[j],-8.),8.)
            vv=np.float32(v*v);square[j]=(2./257)*vv+(255./257)*square[j]
            if abs(square[j])<1e-100:square[j]=0.
            variance=max(square[j]-ema[3,j]*ema[3,j],0.);floor=(.2*std[j])**2
            f[step,448+j]=min(max((v-ema[3,j])/np.sqrt(variance+floor),-8.),8.)
            for s in range(5):
                index=112*s+j
                if abs(f[step,index])<np.float32(1e-30):f[step,index]=0.
        for j in range(8):f[step,560+j]=x[step,104+j]<-5
    return f


def features(x,norm):
    f=compiled_features(x,norm['mean'],norm['std'])
    assert f.shape==(len(x),568) and np.isfinite(f).all()
    return f
