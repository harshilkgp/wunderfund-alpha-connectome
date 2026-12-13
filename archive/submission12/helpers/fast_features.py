"""Contiguous causal feature scans, with static readouts only at requested rows."""
import numpy as np
from numba import njit


@njit(nogil=True)
def cnn_features(x,mean,std):
    out=np.empty((len(x),344),np.float32);ema=np.zeros((2,112),np.float64)
    for step in range(len(x)):
        for j in range(112):
            v=min(max(x[step,j],np.float32(-6)),np.float32(6))
            if step==0:ema[0,j]=v;ema[1,j]=v
            out[step,j]=min(max((v-mean[j])/std[j],np.float32(-8)),np.float32(8))
            for s in range(2):
                alpha=2./(17 if s==0 else 257);ema[s,j]=alpha*v+(1-alpha)*ema[s,j]
                if abs(ema[s,j])<1e-100:ema[s,j]=0.
                out[step,112+112*s+j]=min(max((v-ema[s,j])/std[j],-8.),8.)
            for s in range(3):
                index=j+112*s
                if abs(out[step,index])<np.float32(1e-30):out[step,index]=0.
        for j in range(8):out[step,336+j]=x[step,104+j]<-5
    return out


@njit(nogil=True)
def static_rows(c,projected,rows):
    f=np.zeros((len(rows),673),np.float32);ema=np.zeros((2,112),np.float64);extra=np.zeros((3,16),np.float64);pos=0
    for step in range(len(c)):
        for j in range(112):
            for s in range(2):
                alpha=2./(33 if s==0 else 513);beta=1-alpha
                if step==0:ema[s,j]=alpha*c[step,j]+np.float64(np.float32(np.float32(beta)*c[step,j]))
                else:ema[s,j]=alpha*c[step,j]+beta*ema[s,j]
        for j in range(16):
            for s in range(3):
                alpha=2./(9 if s==0 else 129 if s==1 else 2049);beta=1-alpha
                if step==0:extra[s,j]=alpha*projected[step,j]+np.float64(np.float32(np.float32(beta)*projected[step,j]))
                else:extra[s,j]=alpha*projected[step,j]+beta*extra[s,j]
        if step==rows[pos]:
            f[pos,0]=1
            for j in range(112):
                f[pos,1+j]=c[step,j]
                for s in range(2):f[pos,241+112*s+j]=c[step,j]-ema[s,j]
            for j in range(8):
                a=c[step,104+j];f[pos,465+j]=a<-5;f[pos,473+j]=a*a
            for j in range(16):
                for s in range(3):f[pos,625+16*s+j]=projected[step,j]-extra[s,j]
            pos+=1
            if pos==len(rows):break
    return f


def fixed_features_at(x,rows,w):
    assert len(rows)>0 and np.all(rows[1:]>rows[:-1])
    c=np.clip(x,-6,6).astype(np.float32);projected=c@w['projection'].T
    f=static_rows(c,projected,rows)
    out=np.column_stack((f[:,:625]@w['coef'].T,f@w['head0'].T+w['bias0'],c[rows,104:112])).astype(np.float32)
    assert np.isfinite(out).all();return out
