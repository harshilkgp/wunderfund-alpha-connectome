"""Prove faster offline grid equals original settings and scoring moments."""
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from submission10.helpers.fast_calibration import calibration_moments
from submission8.helpers.evaluate import moments,score


def main():
    rng=np.random.default_rng(102201)
    with np.load(ROOT/'runs/v10_spectral/selection_cache/00002.npz') as z:
        y=z['y'];mask=z['scored'];alt=z['alternate'];actual=z['epoch2_ema']
    records=[]
    for p in (actual,rng.normal(size=y.shape).astype(np.float32),rng.normal(0,3,size=y.shape).astype(np.float32)):
        grid=[(s,q) for s in (.5,.75,1.,1.25,1.5) for q in (.85,1.,1.15)]
        bases=np.stack([np.sign(p)*abs(p)**q for q in (.85,1.,1.15)])
        pp=(np.asarray((.5,.75,1.,1.25,1.5),np.float32)[:,None,None,None]*bases[None]).reshape(15,len(p),2)
        for k,(s,q) in enumerate(grid):np.testing.assert_array_equal(pp[k],s*np.sign(p)*abs(p)**q)
        t=time.perf_counter();fast=calibration_moments(y,p,mask,alt);cold=time.perf_counter()-t
        t=time.perf_counter();fast=calibration_moments(y,p,mask,alt);warm=time.perf_counter()-t
        t=time.perf_counter();original=np.asarray([[moments(y[keep],pred[keep]) for pred in pp] for keep in (mask,alt)]);slow=time.perf_counter()-t
        np.testing.assert_allclose(fast,original,atol=2e-9,rtol=2e-12)
        err=float(abs(score(fast)-score(original)).max());assert err<1e-12,err
        records.append(dict(rows=len(y),prediction_grid_bit_exact=True,moments_max_error=float(abs(fast-original).max()),score_max_error=err,cold_seconds=cold,warm_seconds=warm,original_seconds=slow,speedup=slow/warm))
    report=dict(unchanged_grid_order=True,checks=records)
    (ROOT/'runs/v10_spectral/calibration_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
