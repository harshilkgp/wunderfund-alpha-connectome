import numpy as np
from numba import njit
from native_math import matvec

@njit
def head_advance(n,f,base,state,current,bcurrent,memory,bmemory,product,mix,bmix,out,bout,skip,bskip,alpha,scales,powers,result):
    context,c,m,p,joint,h,s,o=state;context[:96]=n;context[96:]=f
    matvec(current,f,c);matvec(memory,n,m)
    for k in range(len(c)):c[k]=max(c[k]+bcurrent[k],np.float32(0))
    for k in range(len(m)):m[k]=np.tanh(m[k]+bmemory[k])
    matvec(product,c,p)
    for k in range(len(p)):p[k]*=m[k]
    joint[:32]=c;joint[32:48]=m;joint[48:64]=p
    matvec(mix,joint,h)
    for k in range(len(h)):h[k]=max(h[k]+bmix[k],np.float32(0))
    matvec(out,h,o);matvec(skip,context,s)
    for k in range(2):
        delta=(o[k]+bout[k])+(s[k]+bskip[k]);raw=np.float32(base[k]+alpha[k]*delta)
        result[k]=scales[k]*np.sign(raw)*abs(raw)**powers[k]
