"""Select a frozen joint-GRU prior plus independent fast spectral residual."""
from pathlib import Path
import os,sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from submission8.helpers.evaluate import moments,score,calibrate
from submission10.helpers.fast_calibration import calibration_moments
from submission14.helpers.evaluate import apply as fast_apply
RUN=ROOT/'runs/v15_combined';RUN.mkdir(exist_ok=True,parents=True)


def event(phase,**kw):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw);p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def main():
    p=RUN/'frozen_selection.json'
    if p.exists():return
    joint=json.loads((ROOT/'runs/v11_joint/frozen_selection.json').read_text());fast=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text())
    assert fast['name']!='unchanged_control'
    blends=(0.,.125,.25,.5,1.);grid=[(s,q) for s in (.5,.75,1.,1.25,1.5) for q in (.85,1.,1.15)]
    definitions=[dict(blend=b,scale=s,power=q) for b in blends for s,q in grid]
    total=np.zeros((len(definitions),2,6));alternate=np.zeros_like(total);reference=np.zeros((2,6));refalt=np.zeros_like(reference);public=np.zeros_like(reference);pubalt=np.zeros_like(reference)
    start=time.perf_counter();groups=range(2,1873,4)
    for i,g in enumerate(groups):
        with np.load(ROOT/f'runs/v14_fast_head/selection_cache/{g:05d}.npz') as z:
            y=z['y'];base=z['base'];raw=z[fast['name']];mask=z['scored'];alt=z['alternate'];rows=z['rows'];delta=raw-base;previous=fast_apply(raw,base,fast)
        with np.load(ROOT/f'runs/v11_joint/selection_cache/{g:05d}.npz') as z:
            np.testing.assert_array_equal(rows,z['rows']);np.testing.assert_array_equal(y,z['y']);prior=calibrate(z[joint['name']],joint)
        reference+=moments(y[mask],previous[mask]);refalt+=moments(y[alt],previous[alt]);public+=moments(y[mask],base[mask]);pubalt+=moments(y[alt],base[alt])
        for j,b in enumerate(blends):
            pred=(prior+b*delta).astype(np.float32);mm=calibration_moments(y,pred,mask,alt);total[j*15:j*15+15]+=mm[0];alternate[j*15:j*15+15]+=mm[1]
        if (i+1)%32==0:event('combined_cached_selection',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    ss=score(total);aa=score(alternate);ref=score(reference);floor=max(float(score(refalt).mean()),float(score(pubalt).mean()))
    eligible=(aa[:,0,None]+aa[None,:,1])/2>=floor-1e-12;objective=(ss[:,0,None]+ss[None,:,1])/2
    index=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),eligible.shape)
    targets=[dict(**definitions[index[k]],target=k,selection_score=float(ss[index[k],k]),alternate_selection_score=float(aa[index[k],k])) for k in range(2)]
    selected=float(np.mean([v['selection_score'] for v in targets]));config=dict(name='joint_prior_fast_memory',joint_state=joint['name'],joint_calibration={k:joint[k] for k in ('scales','powers')},
      head_state=fast['name'],targets=targets,selection_score=selected,reference_fast14_score=float(ref.mean()),public9_score=float(score(public).mean()),
      alternate_floor_mean=floor,improved_on_selection=bool(selected>max(float(ref.mean()),float(score(public).mean()))+1e-8),
      rule='Both component states frozen before selection; same468valid%4==2; targetwise residual shrinkage/calibration; mean every20 at least frozen14andpublic9',
      computation='One jointly trained GRU/CNN prior plus independent spectral/current residual. The residual is a function of spectral/raw features only, so a second public9 GRU is not needed at inference.',
      training='No new model training or label refit; frozen joint11 and fixed fast14 head',public_score=None,requested_public_score=.67,requested_score_verified=False)
    np.savez(RUN/'selection_moments.npz',official=total,alternate=alternate,reference=reference,reference_alternate=refalt,public=public,public_alternate=pubalt)
    p.write_text(json.dumps(config,indent=2));event('combined_selection_frozen',**config)


if __name__=='__main__':main()
