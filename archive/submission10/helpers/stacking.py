"""Linear or observed-state-conditioned forecast blend; no labels at inference."""
import numpy as np
from numba import njit


def design(base,spectral,raw_a=None,a_mean=None,a_std=None,gated=False,cnn=None):
    p=np.column_stack((base,spectral) if cnn is None else (base,cnn,spectral)).astype(np.float32)
    if not gated:return p
    a=np.clip((np.clip(raw_a,-6,6)-a_mean)/a_std,-3,3).astype(np.float32)
    return np.column_stack((p,a,(a[:,:,None]*p[:,None,:]).reshape(len(p),8*p.shape[1]))).astype(np.float32)


@njit(inline='always')
def combine(base,spectral,x,coef,bias,scales,powers,a_mean,a_std,gated,out):
    for k in range(2):
        value=bias[k]+coef[k,0]*base[0]+coef[k,1]*base[1]+coef[k,2]*spectral[0]+coef[k,3]*spectral[1]
        if gated[0]:
            for j in range(8):
                a=min(max((min(max(x[104+j],np.float32(-6)),np.float32(6))-a_mean[j])/a_std[j],np.float32(-3)),np.float32(3))
                value+=coef[k,4+j]*a
                value+=coef[k,12+4*j]*(a*base[0])+coef[k,13+4*j]*(a*base[1])
                value+=coef[k,14+4*j]*(a*spectral[0])+coef[k,15+4*j]*(a*spectral[1])
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


@njit(inline='always')
def joint_combine(gru,cnn,spectral,x,coef,bias,scales,powers,a_mean,a_std,gated,out):
    for k in range(2):
        value=bias[k]+coef[k,0]*gru[0]+coef[k,1]*gru[1]+coef[k,2]*cnn[0]+coef[k,3]*cnn[1]+coef[k,4]*spectral[0]+coef[k,5]*spectral[1]
        if gated[0]:
            for j in range(8):
                a=min(max((min(max(x[104+j],np.float32(-6)),np.float32(6))-a_mean[j])/a_std[j],np.float32(-3)),np.float32(3))
                value+=coef[k,6+j]*a
                value+=coef[k,14+6*j]*(a*gru[0])+coef[k,15+6*j]*(a*gru[1])
                value+=coef[k,16+6*j]*(a*cnn[0])+coef[k,17+6*j]*(a*cnn[1])
                value+=coef[k,18+6*j]*(a*spectral[0])+coef[k,19+6*j]*(a*spectral[1])
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]
