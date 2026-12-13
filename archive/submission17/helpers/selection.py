"""Freeze one compact readout and its shrinkage on468selection sequences."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission17.helpers.core import *
from threadpoolctl import threadpool_limits


def cache():
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256((ROOT/'runs/v15_combined/frozen_selection.json').read_bytes()+(ROOT/'runs/v14_fast_head/orthogonal_epoch_5.pt').read_bytes()).hexdigest()
    manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint),indent=2));groups=list(range(2,1873,4));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    encoder=Encoder();head=parent_head();reader=Reader('valid');start=time.perf_counter()
    for i,g in enumerate(missing):
        with np.load(ROOT/f'runs/v14_fast_head/selection_cache/{g:05d}.npz') as z:
            result={k:z[k] for k in ('y','scored','alternate','rows')};rows=result['rows'].astype(np.int64);public=z['base'];old_delta=z[PARENT['head_state']]-public
        with np.load(ROOT/f'runs/v11_joint/selection_cache/{g:05d}.npz') as z:prior=calibrate(z[PARENT['joint_state']],PARENT['joint_calibration'])
        x,y,m=reader.read(g);np.testing.assert_array_equal(y[rows],result['y']);f=encoder.extract(x,rows);_,mixed,delta=fast_features(head,f)
        base=calibrate((prior+ALPHA*delta).astype(np.float32),CALIB);old=calibrate((prior+ALPHA*old_delta).astype(np.float32),CALIB)
        np.testing.assert_allclose(base,old,atol=2e-6,rtol=0)
        result.update(basis=np.column_stack((mixed,delta)).astype(np.float32),prior=prior,base=base)
        p=folder/f'{g:05d}.npz';tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,p)
        if (i+1)%32==0 or i+1==len(missing):event('metric_readout_selection_features',groups=len(groups)-len(missing)+i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    path=RUN/'frozen_selection.json'
    if path.exists():return
    states=candidates();folder=cache();names=list(states);coefs=[decoded_candidate(states[name]) for name in names];blends=(.25,.5,1.)
    total=np.zeros((len(names),3,2,6));alternate=np.zeros_like(total);reference=np.zeros((2,6));refalt=np.zeros_like(reference)
    for g in range(2,1873,4):
        with np.load(folder/f'{g:05d}.npz') as z:
            y=z['y'];m=z['scored'];a=z['alternate'];basis=z['basis'];prior=z['prior'];base=z['base'];reference+=moments(y[m],base[m]);refalt+=moments(y[a],base[a])
            for j,coef in enumerate(coefs):
                for k,blend in enumerate(blends):
                    pred=numpy_apply(basis,prior,coef,[blend,blend]);total[j,k]+=moments(y[m],pred[m]);alternate[j,k]+=moments(y[a],pred[a])
    ss=score(total);aa=score(alternate);ref=score(reference);floor=score(refalt);choices=[]
    for j,name in enumerate(names):
        s=np.vstack((ref,ss[j]));a=np.vstack((floor,aa[j]));bb=(0.,)+blends
        eligible=(a[:,0,None]+a[None,:,1])/2>=floor.mean()-1e-12;objective=(s[:,0,None]+s[None,:,1])/2
        idx=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),eligible.shape)
        choices.append(dict(name=name,blends=[bb[v] for v in idx],selection_score=float(objective[idx]),target_scores=[float(s[idx[k],k]) for k in range(2)],alternate_target_scores=[float(a[idx[k],k]) for k in range(2)]))
    best=max(choices,key=lambda v:v['selection_score']);improved=best['selection_score']>float(ref.mean())+1e-8
    config=dict(**best,improved_on_selection=bool(improved),reference15_score=float(ref.mean()),reference15_target_scores=ref.tolist(),reference15_alternate_target_scores=floor.tolist(),candidates=choices,parent=PARENT,
                selection_rule='One complete38parameter fit; target shrinkage0/.25/.5/1 before final fixed15calibration;468valid%4==2; mean every20 floor at15',
                audit_rule='Frozen before odd-group audit; no odd targets used to refit. Provided validation repeatedly examined across experiments.',
                public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False)
    path.write_text(json.dumps(config,indent=2));np.savez(RUN/'selection_moments.npz',official=total,alternate=alternate,reference=reference,reference_alternate=refalt)
    event('metric_readout_selection_frozen',name=config['name'],score=config['selection_score'],parent=float(ref.mean()),improved=bool(improved))


if __name__=='__main__':main()
