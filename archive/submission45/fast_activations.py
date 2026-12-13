"""Float32 cubic Hermite lookups; pure math tables, no learned/external data."""
import numpy as np
from numba import njit


def coefficients(y,derivative,step):
    delta=y[1:]-y[:-1];a=y[:-1];b=step*derivative[:-1]
    c=3*delta-step*(2*derivative[:-1]+derivative[1:]);d=-2*delta+step*(derivative[:-1]+derivative[1:])
    return np.ascontiguousarray(np.column_stack((a,b,c,d)),np.float32)


_tx=np.arange(289,dtype=np.float64)/32;_ty=np.tanh(_tx)
TANH=coefficients(_ty,1-_ty*_ty,1/32)
_sx=np.arange(289,dtype=np.float64)/16;_sy=1/(1+np.exp(_sx))
SIGMOID=coefficients(_sy,-_sy*(1-_sy),1/16)


@njit(inline='always',fastmath={'contract','reassoc'})
def fast_tanh(value):
    v=np.float32(value);a=abs(v)
    if a>=np.float32(9):return np.float32(1) if v>=0 else np.float32(-1)
    if a<np.float32(1e-4):return v
    u=a*np.float32(32);i=np.int32(u);t=u-np.float32(i)
    y=((TANH[i,3]*t+TANH[i,2])*t+TANH[i,1])*t+TANH[i,0]
    return y if v>=0 else -y


@njit(inline='always',fastmath={'contract','reassoc'})
def fast_sigmoid(value):
    v=np.float32(value);a=abs(v)
    if a<np.float32(1e-6):return np.float32(.5)+v*np.float32(.25)
    if a>=np.float32(18):
        if v>=0:return np.float32(1)
        if a>=np.float32(80):return np.float32(0)
        e=np.exp(v);return e/(np.float32(1)+e)
    u=a*np.float32(16);i=np.int32(u);t=u-np.float32(i)
    y=((SIGMOID[i,3]*t+SIGMOID[i,2])*t+SIGMOID[i,1])*t+SIGMOID[i,0]
    return np.float32(1)-y if v>=0 else y
