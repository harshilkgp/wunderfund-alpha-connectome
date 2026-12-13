"""Preallocated, single-threaded submission6-equivalent streaming callback.

Copy beside the existing submission6 weights.npz to use as a standalone runtime.
The optional weights_path argument supports isolated development comparisons.
"""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

NAMES=('w0','r0','b0','w1','r1','b1','base_w','base_b','projection','coef',
       'head0','bias0','head1','bias1','head2','bias2','powers','scales')

@njit
def gru(x,h,w,r,b,a,q):
    np.dot(w,x,a)
    np.dot(r,h,q)
    for i in range(128):
        z=np.float32(1)/(np.float32(1)+np.exp(-(a[i]+b[i]+q[i]+b[384+i])))
        reset=np.float32(1)/(np.float32(1)+np.exp(-(a[128+i]+b[128+i]+q[128+i]+b[512+i])))
        candidate=np.tanh(a[256+i]+b[256+i]+reset*(q[256+i]+b[640+i]))
        value=(np.float32(1)-z)*candidate+z*h[i]
        h[i]=np.float32(0) if abs(value)<np.float32(1e-30) else value

@njit
def advance(x,h0,h1,ema,extra,readout_ema,previous,f,output,
            a0,a1,q0,q1,base,projected,l0,l1,value,
            w0,r0,b0,w1,r1,b1,base_w,base_b,projection,coef,
            head0,bias0,head1,bias1,head2,bias2,powers,scales):
    gru(x,h0,w0,r0,b0,a0,q0)
    gru(h0,h1,w1,r1,b1,a1,q1)
    np.dot(base_w,h1,base)
    base+=base_b
    f[0]=1
    for j in range(112):
        clipped=min(max(x[j],np.float32(-6)),np.float32(6))
        f[1+j]=clipped
        ema[0,j]+=np.float32(2/33)*(clipped-ema[0,j])
        ema[1,j]+=np.float32(2/513)*(clipped-ema[1,j])
        if abs(ema[0,j])<np.float32(1e-30):ema[0,j]=np.float32(0)
        if abs(ema[1,j])<np.float32(1e-30):ema[1,j]=np.float32(0)
        f[241+j]=clipped-ema[0,j]
        f[353+j]=clipped-ema[1,j]
    f[113:241]=h1
    for j in range(8):
        a=f[105+j]
        f[465+j]=a < -5
        f[473+j]=a*a
        f[481+2*j]=a*base[0]
        f[482+2*j]=a*base[1]
    for j in range(128):
        f[497+j]=np.float32(0) if abs(h1[j])<np.float32(1e-15) else h1[j]*h1[j]
        f[673+j]=h0[j]
        f[801+j]=np.float32(0) if abs(h0[j])<np.float32(1e-15) else h0[j]*h0[j]
    np.dot(projection,f[1:113],projected)
    for s in range(3):
        alpha=np.float32(2/(9 if s==0 else 129 if s==1 else 2049))
        for j in range(16):
            extra[s,j]+=alpha*(projected[j]-extra[s,j])
            if abs(extra[s,j])<np.float32(1e-30):extra[s,j]=np.float32(0)
            f[625+16*s+j]=projected[j]-extra[s,j]
    np.dot(head0,f[:673],l0)
    for j in range(len(l0)):
        l0[j]=max(l0[j]+bias0[j],np.float32(0))
    np.dot(head1,l0,l1)
    for j in range(len(l1)):
        l1[j]=max(l1[j]+bias1[j],np.float32(0))
    np.dot(coef,f,value)
    correction=head2@l1
    for k in range(2):
        value[k]+=correction[k]+bias2[k]
        value[k]+=projected[16+k]-previous[k]
        previous[k]=projected[16+k]
        for s in range(3):
            alpha=2/(9 if s==0 else 129 if s==1 else 2049)
            projected_value=projected[18+2*s+k]
            readout_ema[s,k]+=alpha*(projected_value-readout_ema[s,k])
            value[k]+=projected_value-np.float32(readout_ema[s,k])
        output[k]=scales[k]*np.sign(value[k])*np.abs(value[k])**powers[k]

class PredictionModel:
    def __init__(self,weights_path=None):
        self.limits=threadpool_limits(limits=1,user_api='blas')
        path=Path(weights_path) if weights_path is not None else Path(__file__).with_name('weights.npz')
        with np.load(path,allow_pickle=False) as z:
            self.weights=tuple(np.asfortranarray(z[name]) if z[name].ndim==2 and z[name].shape[0]>2 else
                               np.ascontiguousarray(z[name]) for name in NAMES)
        self.h0=np.zeros(128,np.float32)
        self.h1=np.zeros(128,np.float32)
        self.ema=np.zeros((2,112),np.float32)
        self.extra=np.zeros((3,16),np.float32)
        self.readout_ema=np.zeros((3,2),np.float64)
        self.previous=np.zeros(2,np.float32)
        self.f=np.zeros(929,np.float32)
        self.output=np.zeros(2,np.float32)
        self.buffers=(np.zeros(384,np.float32),np.zeros(384,np.float32),
                      np.zeros(384,np.float32),np.zeros(384,np.float32),
                      np.zeros(2,np.float32),np.zeros(24,np.float32),
                      np.zeros(64,np.float32),np.zeros(32,np.float32),np.zeros(2,np.float32))
        self.seq=None
        self.step=-1

    def predict(self,point):
        step=int(point.step_in_seq)
        x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected 112 features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('A new sequence must start at zero')
            self.seq=point.seq_ix;self.step=-1
            self.h0.fill(0);self.h1.fill(0);self.ema[:]=np.clip(x,-6,6)
            initial=self.weights[8]@self.ema[0]
            self.extra[:]=initial[:16];self.previous[:]=initial[16:18]
            self.readout_ema[:]=initial[18:].reshape(3,2)
        if step!=self.step+1:raise ValueError('Rows must arrive in sequence order')
        self.step=step
        advance(x,self.h0,self.h1,self.ema,self.extra,self.readout_ema,self.previous,self.f,self.output,
                *self.buffers,*self.weights)
        return self.output.copy() if point.need_prediction else None
