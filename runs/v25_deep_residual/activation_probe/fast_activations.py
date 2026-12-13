"""Range-reduced, float32-accurate neural activations for native CPU loops."""
import numpy as np
from numba import njit,types
from numba.core.extending import intrinsic


@intrinsic
def bits_float32(typingctx,value):
    if value!=types.uint32:raise TypeError('uint32 required')
    def codegen(context,builder,sig,args):return builder.bitcast(args[0],context.get_value_type(types.float32))
    return types.float32(types.uint32),codegen


@njit(inline='always')
def exp_negative(x):
    n=np.int32(np.floor(x*np.float32(1.4426950408889634)+np.float32(.5)))
    r=np.float32(np.float64(x)-np.float64(n)*.6931471805599453094)
    p=np.float32(1/5040)
    p=p*r+np.float32(1/720);p=p*r+np.float32(1/120);p=p*r+np.float32(1/24)
    p=p*r+np.float32(1/6);p=p*r+np.float32(.5);p=p*r+np.float32(1);p=p*r+np.float32(1)
    scale=bits_float32(np.uint32(np.int32(n+127)<<np.int32(23)))
    return scale*p


@njit(inline='always')
def fast_sigmoid(value):
    v=np.float32(value)
    if v>=np.float32(17):return np.float32(1)
    if v<=np.float32(-80):return np.float32(0)
    if v>=0:
        e=exp_negative(-v);return np.float32(1)/(np.float32(1)+e)
    e=exp_negative(v);return e/(np.float32(1)+e)


@njit(inline='always')
def fast_tanh(value):
    v=np.float32(value);a=abs(v)
    if a>=np.float32(10):return np.float32(1) if v>=0 else np.float32(-1)
    if a<np.float32(.25):
        z=v*v
        return v*(np.float32(1)+z*(np.float32(-1/3)+z*(np.float32(2/15)+z*(np.float32(-17/315)+z*(np.float32(62/2835)+z*np.float32(-1382/155925))))))
    e=exp_negative(np.float32(-2)*a);y=(np.float32(1)-e)/(np.float32(1)+e)
    return y if v>=0 else -y
