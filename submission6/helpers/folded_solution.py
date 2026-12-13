"""Folded temporal readout: project linear EMA features before updating state."""
import numpy as np
from numba import njit
from encoder import PredictionModel as Encoder, gru

@njit
def advance(x,h0,h1,ema,extra,readout_ema,previous,f,output,w0,r0,b0,w1,r1,b1,
            base_w,base_b,projection,coef,head0,bias0,head1,bias1,head2,bias2,powers,scales):
    gru(x,h0,w0,r0,b0);gru(h0,h1,w1,r1,b1)
    base=base_w@h1+base_b
    clipped=np.minimum(np.maximum(x,np.float32(-6)),np.float32(6))
    f[0]=1;f[1:113]=clipped;f[113:241]=h1
    for j in range(112):
        ema[0,j]+=np.float32(2/33)*(clipped[j]-ema[0,j])
        ema[1,j]+=np.float32(2/513)*(clipped[j]-ema[1,j])
        f[241+j]=clipped[j]-ema[0,j];f[353+j]=clipped[j]-ema[1,j]
    for j in range(8):
        a=clipped[104+j]
        f[465+j]=a < -5;f[473+j]=a*a
        f[481+2*j]=a*base[0];f[482+2*j]=a*base[1]
    f[497:625]=h1*h1
    projected=projection@clipped
    for s in range(3):
        alpha=np.float32(2/(9 if s==0 else 129 if s==1 else 2049))
        for j in range(16):
            extra[s,j]+=alpha*(projected[j]-extra[s,j])
            f[625+16*s+j]=projected[j]-extra[s,j]
    f[673:801]=h0;f[801:929]=h0*h0
    layer0=np.maximum(head0@f[:673]+bias0,np.float32(0))
    layer1=np.maximum(head1@layer0+bias1,np.float32(0))
    value=coef@f+head2@layer1+bias2
    for k in range(2):
        value[k]+=projected[16+k]-previous[k]
        previous[k]=projected[16+k]
        for s in range(3):
            alpha=2/(9 if s==0 else 129 if s==1 else 2049)
            projected_value=projected[18+2*s+k]
            readout_ema[s,k]+=alpha*(projected_value-readout_ema[s,k])
            value[k]+=projected_value-np.float32(readout_ema[s,k])
        output[k]=scales[k]*np.sign(value[k])*np.abs(value[k])**powers[k]

class PredictionModel(Encoder):
    def __init__(self):
        super().__init__()
        self.f=np.empty(929,np.float32)
        self.readout_ema=np.zeros((3,2),np.float64)
        self.previous=np.zeros(2,np.float32)

    def predict(self,point):
        step=int(point.step_in_seq);x=np.asarray(point.state,dtype=np.float32)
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
        advance(x,self.h0,self.h1,self.ema,self.extra,self.readout_ema,self.previous,self.f,self.output,*self.weights)
        return self.output.copy() if point.need_prediction else None
