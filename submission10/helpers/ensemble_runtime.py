"""Causal multi-rate spectral memory combined with a complementary forecaster."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from spectral_net import PredictionModel as SpectralModel
from stacking import combine,joint_combine


class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        with np.load(root/'ensemble.npz',allow_pickle=False) as z:
            family=str(z['family'].item())
            fused=bool(z['fused'].item()) if 'fused' in z.files else False
            self.weights=tuple(np.ascontiguousarray(z[k],dtype=np.float32) for k in ('coef','bias','scales','powers','a_mean','a_std'))+(np.ascontiguousarray(z['gated'],dtype=np.int8),)
        self.joint=family in ('joint_spectral','joint_spectral_gated')
        count=(62 if self.weights[-1][0] else 6) if self.joint else (44 if self.weights[-1][0] else 4)
        assert self.weights[0].shape==(2,count)
        self.spectral=SpectralModel(root/'spectral_weights.npz');self.base=None;self.fused=None
        if family in ('control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated'):
            from backbone import PredictionModel as BaseModel
            self.base=BaseModel()
        if family in ('control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated') and fused:
            from fused import advance_all
            self.fused=advance_all;cnn=self.base.new;gru=self.base.old;s=self.spectral
            self.cstate=(cnn.ema,cnn.history,cnn.f,cnn.h,cnn.n,cnn.joint,cnn.q,cnn.output)
            self.gstate=(gru.h0,gru.h1,gru.ema,gru.extra,gru.f,gru.output,*gru.buffers)
            self.sstate=(s.ema,s.square,s.sr,s.si,s.f,s.h,s.n,s.p,s.y,s.m,s.latent,s.output)
            if hasattr(self.base,'fusion_state'):self.pstate=(*self.base.fusion_state,self.base.output)
            elif hasattr(self.base,'context'):self.pstate=(self.base.context,self.base.hidden,self.base.output)
            else:self.pstate=(self.base.output,)
        elif family=='gru_spectral':
            from legacy_gru import PredictionModel as BaseModel
            self.base=BaseModel(root/'legacy_weights.npz')
        elif family=='tcn_spectral':
            from temporal_net import PredictionModel as BaseModel
            self.base=BaseModel(root/'network_weights.npz')
        elif family not in ('spectral','control_spectral','control_spectral_gated','joint_spectral','joint_spectral_gated'):raise ValueError('Unknown spectral ensemble family')
        self.zero=np.zeros(2,np.float32);self.output=np.zeros(2,np.float32);self.seq=None;self.step=-1
        if self.fused is not None:
            from fused import create_kernel
            self.kernel=create_kernel(self.cstate,self.base.new.weights,self.gstate,self.base.old.weights,
              self.sstate,self.spectral.weights,self.pstate,self.base.weights,self.weights,self.output)

    def predict(self,point):
        if self.fused is not None:
            x=np.asarray(point.state,dtype=np.float32);step=int(point.step_in_seq)
            if x.shape!=(112,):raise ValueError('Expected112features')
            if point.seq_ix!=self.seq:
                if step!=0:raise ValueError('Sequence must begin at zero')
                self.seq=point.seq_ix;self.step=-1;self.base.new.history.fill(0)
                old=self.base.old;old.h0.fill(0);old.h1.fill(0);old.ema[:]=np.clip(x,-6,6)
                old.extra[:]=old.weights[8]@old.ema[0];self.spectral.sr.fill(0);self.spectral.si.fill(0)
            if step!=self.step+1:raise ValueError('Rows must arrive sequentially')
            self.step=step
            self.kernel.advance(x,step)
            return self.output.copy() if point.need_prediction else None
        spectral=self.spectral.predict(point)
        if self.joint:
            tcn=self.base.new.predict(point);gru=self.base.old.predict(point)
            if not point.need_prediction:return None
            joint_combine(gru,tcn,spectral,np.asarray(point.state,dtype=np.float32),*self.weights,self.output)
            return self.output.copy()
        base=self.base.predict(point) if self.base is not None else self.zero
        if not point.need_prediction:return None
        combine(base,spectral,np.asarray(point.state,dtype=np.float32),*self.weights,self.output)
        return self.output.copy()
