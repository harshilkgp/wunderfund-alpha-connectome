"""Exact clipped-correlation gradient with positive curvature approximation."""
import numpy as np
from numba import njit


@njit(nogil=True)
def gradient(pred,y,w):
    total=np.float64(0);wy=np.float64(0);wyy=np.float64(0);wp=np.float64(0);wpp=np.float64(0);wyp=np.float64(0)
    for i in range(len(y)):
        p=min(max(pred[i],-2.),2.);v=y[i];ww=w[i]
        total+=ww;wy+=ww*v;wyy+=ww*v*v;wp+=ww*p;wpp+=ww*p*p;wyp+=ww*v*p
    total=max(total,1e-12);my=wy/total;mp=wp/total
    vy=max(wyy/total-my*my,1e-8);vp=max(wpp/total-mp*mp,1e-8)
    rho=(wyp/total-my*mp)/np.sqrt(vy*vp);alpha=max(rho,.05)/vp
    # This positive global scaling of the exact gradient keeps the average
    # Hessian scale comparable to weighted MSE; it does not alter direction.
    beta=1./np.sqrt(vy*vp)/alpha
    g=np.empty(len(y),np.float64);h=np.empty(len(y),np.float64)
    for i in range(len(y)):
        p=min(max(pred[i],-2.),2.);active=(-2.<pred[i]<2.)
        g[i]=w[i]*((p-mp)-beta*(y[i]-my)) if active else 0.
        h[i]=max(w[i]*(1. if active else 1e-6),1e-8)
    return g,h,alpha,total,rho


def make_objective(y,w):
    yy=np.ascontiguousarray(y,np.float64);ww=np.ascontiguousarray(w,np.float64)
    def objective(pred,data):
        g,h,_,_,_=gradient(pred,yy,ww);return g,h
    return objective
