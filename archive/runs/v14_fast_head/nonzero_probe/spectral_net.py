"""CPU streaming spectral memory: current/past input only, bounded state."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

NAMES=('mean','std','embed','bembed','lnw','lnb','project','bproject',
       'ar','ai','b','cr','ci','direct','mix','bmix','head','bhead','skip','bskip','scales','powers','stride')


@njit
def layer_norm(x,w,b,out):
    mean=0.
    for j in range(len(x)):mean+=x[j]
    mean/=len(x);var=0.
    for j in range(len(x)):var+=(x[j]-mean)**2
    scale=1/np.sqrt(var/len(x)+1e-5)
    for j in range(len(x)):out[j]=(x[j]-mean)*scale*w[j]+b[j]


@njit
def advance(x,step,ema,square,sr,si,f,h,n,p,y,m,latent,out,
            mean,std,embed,bembed,lnw,lnb,project,bproject,
            ar,ai,b,cr,ci,direct,mix,bmix,head,bhead,skip,bskip,scales,powers,stride):
    for j in range(112):
        v=min(max(x[j],np.float32(-6)),np.float32(6))
        if step==0:
            for s in range(4):ema[s,j]=v
            square[j]=np.float64(np.float32(v*v))
        f[j]=min(max((v-mean[j])/std[j],np.float32(-8)),np.float32(8))
        for s in range(4):
            alpha=2./(9 if s==0 else 129 if s==1 else 2049 if s==2 else 257)
            ema[s,j]=alpha*v+(1-alpha)*ema[s,j]
            if abs(ema[s,j])<1e-100:ema[s,j]=0.
            if s<3:f[112+112*s+j]=min(max((v-ema[s,j])/std[j],-8.),8.)
        # Match offline float32 x*x before its float64 causal filter.
        vv=np.float32(v*v);square[j]=(2./257)*vv+(255./257)*square[j]
        if abs(square[j])<1e-100:square[j]=0.
        variance=max(square[j]-ema[3,j]*ema[3,j],0.)
        floor=(.2*std[j])**2
        f[448+j]=min(max((v-ema[3,j])/np.sqrt(variance+floor),-8.),8.)
        for s in range(5):
            index=112*s+j
            if abs(f[index])<np.float32(1e-30):f[index]=0.
    for j in range(8):f[560+j]=x[104+j]<-5
    channels=len(h)
    if step%stride[0]==0:
        np.dot(embed,f,h)
        for j in range(len(h)):h[j]=max(h[j]+bembed[j],np.float32(0))
        for layer in range(len(project)):
            layer_norm(h,lnw[layer],lnb[layer],n)
            np.dot(project[layer],n,p)
            for j in range(channels):
                u=np.tanh(p[j]+bproject[layer,j])
                gate=1/(1+np.exp(-(p[channels+j]+bproject[layer,channels+j])))
                value=np.float64(direct[layer,j])*u
                for mode in range(sr.shape[2]):
                    oldr=sr[layer,j,mode];oldi=si[layer,j,mode]
                    rr=ar[layer,j,mode]*oldr-ai[layer,j,mode]*oldi+b[layer,j,mode]*u
                    ii=ar[layer,j,mode]*oldi+ai[layer,j,mode]*oldr
                    if abs(rr)<1e-30:rr=0.
                    if abs(ii)<1e-30:ii=0.
                    sr[layer,j,mode]=rr;si[layer,j,mode]=ii
                    value+=2*(cr[layer,j,mode]*rr-ci[layer,j,mode]*ii)
                y[j]=np.tanh(np.float32(value))*gate
            np.dot(mix[layer],y,m)
            for j in range(channels):h[j]+=np.float32(.5)*(m[j]+bmix[layer,j])
        layer_norm(h,lnw[len(project)],lnb[len(project)],n)
        for k in range(2):
            value=np.float64(bhead[k])
            for j in range(channels):value+=np.float64(head[k,j])*n[j]
            latent[k]=value
    # Float32 BLAS matches the trained linear head and avoids112*5 serial
    # double-precision multiplies for each of the two current-row outputs.
    np.dot(skip,f,out)
    for k in range(2):
        value=np.float64(latent[k])+np.float64(bskip[k])+np.float64(out[k])
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


class PredictionModel:
    def __init__(self,weights_path=None):
        self.limits=threadpool_limits(limits=1,user_api='blas')
        path=Path(weights_path) if weights_path else Path(__file__).with_name('weights.npz')
        with np.load(path,allow_pickle=False) as z:weights=[np.ascontiguousarray(z[k]) for k in NAMES]
        weights[2]=np.asfortranarray(weights[2])
        for index in (6,14):weights[index]=tuple(np.asfortranarray(a) for a in weights[index])
        self.weights=tuple(weights);layers,channels,modes=self.weights[8].shape
        self.ema=np.zeros((4,112),np.float64);self.square=np.zeros(112,np.float64)
        self.sr=np.zeros((layers,channels,modes),np.float64);self.si=np.zeros_like(self.sr)
        self.f=np.zeros(568,np.float32);self.h=np.zeros(channels,np.float32);self.n=np.zeros_like(self.h)
        self.p=np.zeros(channels*2,np.float32);self.y=np.zeros_like(self.h);self.m=np.zeros_like(self.h)
        self.latent=np.zeros(2,np.float32);self.output=np.zeros(2,np.float32);self.seq=None;self.step=-1

    def predict(self,point):
        step=int(point.step_in_seq);x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected 112 features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('Sequence must begin at zero')
            self.seq=point.seq_ix;self.step=-1;self.sr.fill(0);self.si.fill(0)
        if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
        self.step=step
        advance(x,step,self.ema,self.square,self.sr,self.si,self.f,self.h,self.n,self.p,self.y,self.m,self.latent,self.output,*self.weights)
        return self.output.copy() if point.need_prediction else None
