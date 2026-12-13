"""Fit coarse weighted isotonic curves with original-fit/source-balanced rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission18.helpers.core import *
from scipy.optimize import isotonic_regression
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1)
    if (RUN/'training_complete.json').exists():return
    folder=ROOT/'runs/v12_latent/train_cache';base=np.array(np.load(ROOT/'runs/v16_conditional/train_cache/base.npy',mmap_mode='r'),np.float64)
    y=np.array(np.load(folder/'y.npy',mmap_mode='r')[::2],np.float64);flags=np.array(np.load(folder/'weight.npy',mmap_mode='r')[::2],np.float64);n=len(y)
    result={};names=[]
    for source in ('balanced','unmasked'):
        weight=np.ones(n);weight[163840:]=.25+.75*(flags[163840:]>.5) if source=='balanced' else .35
        for bins in (9,17,33):
            knots=[];values=[]
            for k in range(2):
                ww=weight*abs(y[:,k]);order=np.argsort(base[:,k],kind='stable');order=order[ww[order]>0]
                p=base[order,k];target=y[order,k];w=ww[order];cum=np.cumsum(w)
                cuts=np.r_[0,np.searchsorted(cum,np.linspace(0,cum[-1],bins+1)[1:-1],side='right'),len(p)]
                assert np.all(np.diff(cuts)>0)
                xx=[];yy=[];mass=[]
                for a,b in zip(cuts[:-1],cuts[1:]):
                    den=w[a:b].sum();xx.append(float(w[a:b]@p[a:b]/den));yy.append(float(w[a:b]@target[a:b]/den));mass.append(den)
                xx=np.asarray(xx);yy=isotonic_regression(np.asarray(yy),weights=np.asarray(mass)).x
                assert np.all(np.diff(xx)>0) and np.all(np.diff(yy)>=0)
                mapped=np.interp(base[:,k],xx,yy);total=ww.sum();mp=ww@mapped/total;vp=ww@(mapped-mp)**2/total
                clipped=np.clip(base[:,k],-2,2);bp=ww@clipped/total;bv=ww@(clipped-bp)**2/total
                vv=(yy-mp)*np.sqrt(bv/vp)
                # Affine scaling preserves the curve's full-output correlation.
                # Match the prior variance when possible and bound the tails.
                scale=min(1.,max(.01,1.9-abs(bp))/max(abs(vv).max(),1e-8));vv=bp+scale*vv
                assert np.max(abs(vv))<2
                knots.append(xx.astype(np.float32));values.append(vv.astype(np.float32))
            i=len(names);name=f'{source}_knots{bins}';names.append(name);result[f'x_{i}']=np.asarray(knots);result[f'y_{i}']=np.asarray(values)
    np.savez(RUN/'curves.npz',names=np.asarray(names),**result)
    report=dict(rows=n,candidates=names,fit_groups='640originalfit+469valid%4==0',source_weights='balanced original1/valid.25+.75mask; unmasked original1/valid.35',
                objective='Coarse weighted isotonic regression on abs(clippedY) weights; piecewise-linear monotone interpolation; fit-only variance/tail scaling',
                parent='frozen15',mask_is_input=False,external_data=False,algorithm_reference='https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.isotonic_regression.html',
                inference='One small monotone interpolation per target after model15; no additional backbone')
    (RUN/'training_complete.json').write_text(json.dumps(report,indent=2));event('monotonic_training_complete',rows=n,candidates=len(names))


if __name__=='__main__':main()
