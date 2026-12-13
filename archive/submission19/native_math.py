"""Float32 row products for small neural matrices; avoid external BLAS dispatch."""
import numpy as np
from numba import njit


@njit(fastmath={'contract','reassoc'})
def matvec(weight,x,out):
    for i in range(weight.shape[0]):
        value=np.float32(0)
        for j in range(weight.shape[1]):value+=weight[i,j]*x[j]
        out[i]=value
