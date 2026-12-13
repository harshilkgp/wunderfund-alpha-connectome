"""Small scalar readout without matrix-library dispatch."""
import numpy as np
from numba import njit


@njit(fastmath={'contract','reassoc'})
def scalar_readout(weight,x):
    value=np.float32(0)
    for j in range(len(x)):value+=weight[0,j]*x[j]
    return value
