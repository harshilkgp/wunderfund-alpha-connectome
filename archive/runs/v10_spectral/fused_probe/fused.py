"""Fuse existing causal kernels to avoid repeated Python dispatch and copies."""
import numpy as np
from numba import njit,typeof
from numba.experimental import jitclass
from legacy_gru import advance as gru_advance
from temporal_net import advance as cnn_advance
from spectral_net import advance as spectral_advance
import backbone


@njit(inline='always')
def networks(x,step,cnn,cweights,gru,gweights,spectral,sweights):
    cnn_advance(x,step,*cnn,*cweights)
    gru_advance(x,*gru,*gweights)
    spectral_advance(x,step,*spectral,*sweights)


@njit(inline='always')
def finish(base,spectral,weights,out):
    coef,bias,scales,powers=weights
    for k in range(2):
        value=bias[k]+coef[k,0]*base[0]+coef[k,1]*base[1]+coef[k,2]*spectral[0]+coef[k,3]*spectral[1]
        out[k]=scales[k]*np.sign(value)*abs(value)**powers[k]


if hasattr(backbone,'correct'):
    from backbone import correct as base_correct

    @njit
    def advance_all(x,step,cnn,cweights,gru,gweights,spectral,sweights,public,pweights,weights,out):
        networks(x,step,cnn,cweights,gru,gweights,spectral,sweights)
        base_correct(gru[0],gru[1],gru[4],cnn[7],gru[5],public[0],public[1],*pweights,public[2])
        finish(public[2],spectral[11],weights,out)
else:
    from backbone import combine as base_combine

    @njit
    def advance_all(x,step,cnn,cweights,gru,gweights,spectral,sweights,public,pweights,weights,out):
        networks(x,step,cnn,cweights,gru,gweights,spectral,sweights)
        base_combine(cnn[7],gru[5],*pweights,public[0])
        finish(public[0],spectral[11],weights,out)


_CLASSES={}


def create_kernel(cnn,cweights,gru,gweights,spectral,sweights,public,pweights,weights,out):
    # One C-owned object keeps arrays/tuples in native state. Python unboxes
    # just the object, current input and clock instead of~100 arrays per row.
    fields=('cnn','cweights','gru','gweights','spectral','sweights','public','pweights','weights','out')
    values=(cnn,cweights,gru,gweights,spectral,sweights,public,pweights,weights,out)
    signature=tuple(typeof(v) for v in values)
    if signature not in _CLASSES:
        @jitclass(list(zip(fields,signature)))
        class Kernel:
            def __init__(self,cnn,cweights,gru,gweights,spectral,sweights,public,pweights,weights,out):
                self.cnn=cnn;self.cweights=cweights;self.gru=gru;self.gweights=gweights
                self.spectral=spectral;self.sweights=sweights;self.public=public;self.pweights=pweights
                self.weights=weights;self.out=out

            def advance(self,x,step):
                advance_all(x,step,self.cnn,self.cweights,self.gru,self.gweights,self.spectral,self.sweights,
                            self.public,self.pweights,self.weights,self.out)
        _CLASSES[signature]=Kernel
    return _CLASSES[signature](*values)
