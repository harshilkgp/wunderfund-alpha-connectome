"""Single-threaded compiled callback for the frozen GRU and temporal head."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits


@njit(fastmath=True)
def dot(a,b):
    out=np.empty(a.shape[0],np.float32)
    for i in range(a.shape[0]):
        total=np.float32(0)
        for j in range(a.shape[1]): total+=a[i,j]*b[j]
        out[i]=total
    return out


@njit
def gru(x, h, w, r, b):
    a = dot(w,x)
    q = dot(r,h)
    updated = np.empty(128, np.float32)
    for i in range(128):
        z = np.float32(1)/(np.float32(1)+np.exp(-(a[i]+b[i]+q[i]+b[384+i])))
        reset = np.float32(1)/(np.float32(1)+np.exp(-(a[128+i]+b[128+i]+q[128+i]+b[512+i])))
        candidate = np.tanh(a[256+i]+b[256+i]+reset*(q[256+i]+b[640+i]))
        value = (np.float32(1)-z)*candidate+z*h[i]
        updated[i] = np.float32(0) if abs(value) < np.float32(1e-30) else value
    h[:] = updated


@njit
def advance(x, h0, h1, ema, extra, f, output, w0, r0, b0, w1, r1, b1,
            base_w, base_b, projection, coef, head0, bias0, head1, bias1, head2, bias2,
            powers, scales):
    gru(x, h0, w0, r0, b0)
    gru(h0, h1, w1, r1, b1)
    base = dot(base_w,h1) + base_b
    clipped = np.minimum(np.maximum(x, np.float32(-6)), np.float32(6))
    f[0] = 1
    f[1:113] = clipped
    f[113:241] = h1
    for j in range(112):
        ema[0,j] += np.float32(2/33)*(clipped[j]-ema[0,j])
        ema[1,j] += np.float32(2/513)*(clipped[j]-ema[1,j])
        f[241+j] = clipped[j]-ema[0,j]
        f[353+j] = clipped[j]-ema[1,j]
    for j in range(8):
        a = clipped[104+j]
        f[465+j] = a < -5
        f[473+j] = a*a
        f[481+2*j] = a*base[0]
        f[482+2*j] = a*base[1]
    f[497:625] = h1*h1
    projected = dot(projection,clipped)
    for s in range(3):
        alpha = np.float32(2/(9 if s == 0 else 129 if s == 1 else 2049))
        for j in range(16):
            extra[s,j] += alpha*(projected[j]-extra[s,j])
            f[625+16*s+j] = projected[j]-extra[s,j]
    layer0 = np.maximum(dot(head0,f) + bias0, np.float32(0))
    layer1 = np.maximum(dot(head1,layer0) + bias1, np.float32(0))
    value = dot(coef,f[:625]) + dot(head2,layer1) + bias2
    for k in range(2):
        output[k] = scales[k]*np.sign(value[k])*np.abs(value[k])**powers[k]


class PredictionModel:
    def __init__(self):
        # Libraries may already have been imported by the scorer. Limit their
        # active pools as well as setting environment limits before our imports.
        self.limits = threadpool_limits(limits=1, user_api='blas')
        with np.load(Path(__file__).resolve().parent/'weights.npz', allow_pickle=False) as archive:
            self.weights = tuple(np.ascontiguousarray(archive[name]) for name in (
                'w0','r0','b0','w1','r1','b1','base_w','base_b','projection','coef',
                'head0','bias0','head1','bias1','head2','bias2','powers','scales'))
        self.h0 = np.zeros(128,np.float32)
        self.h1 = np.zeros(128,np.float32)
        self.ema = np.zeros((2,112),np.float32)
        self.extra = np.zeros((3,16),np.float32)
        self.f = np.empty(673,np.float32)
        self.output = np.empty(2,np.float32)
        self.seq = None
        self.step = -1

    def predict(self, point):
        step = int(point.step_in_seq)
        x = np.asarray(point.state,dtype=np.float32)
        if x.shape != (112,): raise ValueError('Expected 112 features')
        if point.seq_ix != self.seq:
            if step != 0: raise ValueError('A new sequence must start at zero')
            self.seq = point.seq_ix
            self.step = -1
            self.h0.fill(0)
            self.h1.fill(0)
            self.ema[:] = np.clip(x,-6,6)
            self.extra[:] = self.weights[8] @ self.ema[0]
        if step != self.step+1: raise ValueError('Rows must arrive in sequence order')
        self.step = step
        advance(x,self.h0,self.h1,self.ema,self.extra,self.f,self.output,*self.weights)
        return self.output.copy() if point.need_prediction else None
