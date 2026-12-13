"""Context for the32-group learning curve, without loading/train changing models."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[2]


def main():
    groups=np.random.default_rng(100110).permutation(np.arange(2,1873,4))[:32];totals=np.zeros((2,2,6))
    with np.load(ROOT/'submission9/stack.npz') as z:coef=z['coef'];bias=z['bias'];powers=z['powers'];scales=z['scales']
    for g in groups:
        with np.load(ROOT/f'runs/v9_recurrent/selection_cache/{g:05d}.npz') as d:
            y=d['y'];gru=d['pass2_model'];mask=d['scored'];alt=d['alternate'];rows=d['rows']
        with np.load(ROOT/f'runs/v8_tcn/selection_cache/{g:05d}.npz') as d:
            np.testing.assert_array_equal(rows,d['rows']);cnn=d['adapt_epoch1_model']
        raw=np.column_stack((gru,cnn))@coef.T+bias;p=np.sign(raw)*abs(raw)**powers*scales
        for i,keep in enumerate((mask,alt)):
            yy=np.clip(y[keep],-2,2).astype(np.float64);pp=np.clip(p[keep],-2,2).astype(np.float64);w=abs(yy)
            totals[i]+=np.stack([w.sum(0),(w*yy).sum(0),(w*yy*yy).sum(0),(w*pp).sum(0),(w*pp*pp).sum(0),(w*yy*pp).sum(0)],axis=-1)
    w,wy,wyy,wp,wpp,wyp=np.moveaxis(totals,-1,0)
    scores=(wyp/w-wy*wp/w**2)/np.sqrt((wyy/w-(wy/w)**2)*(wpp/w-(wp/w)**2))
    report=dict(groups=groups.tolist(),public9_official=scores[0].tolist(),public9_every20=scores[1].tolist(),public9_screen_wp=float(scores[0].mean()),scope='Same32learning-curve groups; not fullvalidation or public score')
    (ROOT/'runs/v10_spectral/screen_reference.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
