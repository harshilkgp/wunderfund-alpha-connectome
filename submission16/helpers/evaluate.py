"""Freeze conditional decoder on468groups, then perform a paired936-group audit."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submission16.helpers.core import *
from threadpoolctl import threadpool_limits
from submission15.helpers.core import apply as parent_apply
from submission14.helpers.evaluate import apply as fast_apply


def cache(states):
    folder=RUN/'selection_cache'; folder.mkdir(exist_ok=True)
    digest=hashlib.sha256()
    for name,state in states.items():
        digest.update(name.encode())
        for key,v in state.items(): digest.update(key.encode()); digest.update(v.numpy().tobytes())
    fingerprint=digest.hexdigest(); manifest=folder/'manifest.json'
    if manifest.exists(): assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,states=list(states)),indent=2))
    groups=list(range(2,1873,4)); missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing: return folder
    models={}
    for name,state in states.items():
        net=ConditionalHead();net.load_state_dict(state);net.eval();models[name]=net
    frozen=Frozen();reader=Reader('valid');start=time.perf_counter()
    for i,g in enumerate(missing):
        with np.load(ROOT/f'runs/v13_boost/selection_features/{g:05d}.npz') as z:
            rows=z['rows'].astype(np.int64);old=z['x'];result={k:z[k] for k in ('y','scored','alternate','rows')}
            cnn=old[:,256:304].copy();tcn=old[:,434:436].copy()
        x,y,mask=reader.read(g);np.testing.assert_array_equal(y[rows],result['y']);np.testing.assert_array_equal(mask[rows],result['scored'])
        f,experts,base=frozen.extract(x,rows,cnn=cnn,tcn=tcn)
        with np.load(ROOT/f'runs/v14_fast_head/selection_cache/{g:05d}.npz') as z:
            public=z['base'];raw=z[PARENT['head_state']]
        with np.load(ROOT/f'runs/v11_joint/selection_cache/{g:05d}.npz') as z:
            prior=calibrate(z[PARENT['joint_state']],PARENT['joint_calibration'])
        reference=parent_apply(raw,public,prior,PARENT)
        np.testing.assert_allclose(base,reference,atol=2e-6,rtol=0)
        result['base']=base
        ff=torch.from_numpy(f);ee=torch.from_numpy(experts);bb=torch.from_numpy(base)
        with torch.no_grad():
            for name,net in models.items(): result[name]=net(ff,ee,bb).numpy().copy()
        path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,path)
        if (i+1)%16==0 or i+1==len(missing):
            event('conditional_selection_predictions',groups=len(groups)-len(missing)+i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def select(states):
    folder=cache(states);names=list(states);blends=(.25,.5,1.)
    total=np.zeros((len(names),len(blends),2,6));alternate=np.zeros_like(total);reference=np.zeros((2,6));refalt=np.zeros_like(reference)
    for i,g in enumerate(range(2,1873,4)):
        with np.load(folder/f'{g:05d}.npz') as z:
            y=z['y'];mask=z['scored'];alt=z['alternate'];base=z['base'];reference+=moments(y[mask],base[mask]);refalt+=moments(y[alt],base[alt])
            for j,name in enumerate(names):
                delta=z[name]-base
                for k,blend in enumerate(blends):
                    pred=base+blend*delta;total[j,k]+=moments(y[mask],pred[mask]);alternate[j,k]+=moments(y[alt],pred[alt])
        if (i+1)%64==0:event('conditional_selection_moments',groups=i+1,total=468)
    ss=score(total);aa=score(alternate);ref=score(reference);floor=score(refalt);choices=[]
    for j,name in enumerate(names):
        # Per-target zero is allowed; no extra power/scale sweep.
        s=np.vstack((ref,ss[j]));a=np.vstack((floor,aa[j]));bb=(0.,)+blends
        eligible=(a[:,0,None]+a[None,:,1])/2>=floor.mean()-1e-12
        objective=(s[:,0,None]+s[None,:,1])/2
        idx=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),eligible.shape)
        choices.append(dict(name=name,blends=[bb[v] for v in idx],selection_score=float(objective[idx]),
                            target_scores=[float(s[idx[k],k]) for k in range(2)],alternate_target_scores=[float(a[idx[k],k]) for k in range(2)]))
    best=max(choices,key=lambda v:v['selection_score']);improved=best['selection_score']>float(ref.mean())+1e-8
    config=dict(**best,improved_on_selection=bool(improved),parent=PARENT,reference15_score=float(ref.mean()),reference15_target_scores=ref.tolist(),reference15_alternate_target_scores=floor.tolist(),
                candidates=choices,selection_rule='468valid%4==2; one complete state; target-specific shrinkage0/.25/.5/1; mean every20>=15; no power/scale optimization',
                audit_rule='Frozen before936odd; no audit tuning. Reused supplied validation has adaptive-reuse limitations.',
                public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False)
    np.savez(RUN/'selection_moments.npz',official=total,alternate=alternate,reference=reference,reference_alternate=refalt)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('conditional_selection_frozen',name=config['name'],score=config['selection_score'],parent=float(ref.mean()),improved=bool(improved))
    return config


def apply(raw,base,config):
    return (base+np.asarray(config['blends'],np.float32)*(raw-base)).astype(np.float32)


def audit(states,config):
    if not config['improved_on_selection']:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No selection improvement; retain previously validated15 and public14'),indent=2));return
    net=ConditionalHead();net.load_state_dict(states[config['name']]);net.eval();frozen=Frozen();reader=Reader('valid')
    groups=np.arange(1,1873,2);folder=RUN/'audit_cache';folder.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists(): assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint),indent=2))
    fastconfig=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text());start=time.perf_counter();records=[]
    # Public14 and15 per-sequence moments are already frozen; recompute parent15
    # predictions to verify alignment, then reuse exact independent control moments.
    with np.load(ROOT/'runs/v15_combined/audit_moments.npz') as z:
        control_groups=z['groups'];controls=z['moments']
    np.testing.assert_array_equal(groups,control_groups)
    for i,g in enumerate(groups):
        path=folder/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z: records.append(z['moments'])
            continue
        x,y,m=reader.read(int(g));alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
        f,experts,base=frozen.extract(x,rows)
        with torch.no_grad():raw=net(torch.from_numpy(f),torch.from_numpy(experts),torch.from_numpy(base)).numpy()
        pred=apply(raw,base,config);value=np.asarray([[moments(y[rows][keep],q[keep]) for q in (pred,base)] for keep in (m[rows],alt[rows])])
        # Old audit_moments contain domain, selected15/fast14/joint11/public9.
        np.testing.assert_allclose(score(value[:,1]),score(controls[i,:,0]),atol=2e-6,rtol=0)
        control=controls[i,:,0];public14=controls[i,:,1]
        value=np.stack((value[:,0],control,public14),axis=1)
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,moments=value,basis=np.column_stack((f[:,432:448],experts[:,4:6])).astype(np.float32),prior=frozen.last_prior,
                 base=base,y=y[rows],scored=m[rows],alternate=alt[rows],rows=rows.astype(np.int16))
        os.replace(tmp,path);records.append(value)
        if (i+1)%16==0 or i+1==len(groups):event('conditional_frozen_audit',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);ss=score(values.sum(0));rng=np.random.default_rng(162250);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=ss[:,0].mean(1)-ss[:,1].mean(1);gain14=ss[:,0].mean(1)-ss[:,2].mean(1)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(official=result(ss[0,0]),every20=result(ss[1,0]),parent15=result(ss[0,1]),parent15_every20=result(ss[1,1]),public14=result(ss[0,2]),public14_every20=result(ss[1,2]),
                official_gain_vs15=float(gain[0]),every20_gain_vs15=float(gain[1]),official_gain_vs14=float(gain14[0]),every20_gain_vs14=float(gain14[1]),
                paired_gain_interval95_vs15=ci[:,0].tolist(),every20_paired_gain_interval95_vs15=ci[:,1].tolist(),audit_sequences=len(groups),
                quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and gain14[0]>0 and gain14[1]>=0 and ci[0,0]>0),public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False,
                limitation='Same provided validation repeatedly used across experiments; local scores do not establish hidden/public0.67.')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('conditional_audit_complete',**report)


if __name__=='__main__':
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    states=candidates();path=RUN/'frozen_selection.json';config=json.loads(path.read_text()) if path.exists() else select(states)
    if not (RUN/'audit_report.json').exists():audit(states,config)
