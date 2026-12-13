"""Equivalent calibration-grid moments with shared powers and fused reduction."""
import numpy as np
from numba import njit


@njit(nogil=True)
def reduce_grid(y,pred,scored,alternate):
    out=np.zeros((2,len(pred),2,6),np.float64)
    for g in range(len(pred)):
        for row in range(len(y)):
            if not scored[row] and not alternate[row]:continue
            for k in range(2):
                yy=np.float64(min(max(y[row,k],np.float32(-2)),np.float32(2)))
                pp=np.float64(min(max(pred[g,row,k],np.float32(-2)),np.float32(2)))
                w=abs(yy);wy=w*yy;wp=w*pp
                for domain in range(2):
                    if (domain==0 and scored[row]) or (domain==1 and alternate[row]):
                        out[domain,g,k,0]+=w
                        out[domain,g,k,1]+=wy
                        out[domain,g,k,2]+=wy*yy
                        out[domain,g,k,3]+=wp
                        out[domain,g,k,4]+=wp*pp
                        out[domain,g,k,5]+=wy*pp
    return out


def calibration_moments(y,p,scored,alternate):
    # Keep precisely the scalar-power float32 NumPy operation used by the
    # original selector. Reuse each power for the five positive scales.
    signs=np.sign(p);absolute=abs(p)
    bases=np.stack([signs*absolute**power for power in (.85,1.,1.15)])
    scales=np.asarray((.5,.75,1.,1.25,1.5),np.float32)
    pred=(scales[:,None,None,None]*bases[None]).reshape(15,len(p),2)
    return reduce_grid(y,pred,scored,alternate)
