"""Select the distilled readout on468groups, then audit936odd groups."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission20.helpers.core import *
from threadpoolctl import threadpool_limits


def cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True);fingerprint=hashlib.sha256((RUN/'fits.npz').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint),indent=2));groups=list(range(2,1873,4));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    frozen=Frozen();reader=Reader('valid');start=time.perf_counter()
    for i,g in enumerate(missing):
        with np.load(ROOT/f'runs/v13_boost/selection_features/{g:05d}.npz') as z:
            rows=z['rows'].astype(np.int64);old=z['x'];cnn=old[:,256:304].copy();tcn=old[:,434:436].copy();del old
        x,y,m=reader.read(g);f,e,base=frozen.extract(x,rows,cnn=cnn,tcn=tcn);alt=(rows>=99)&((rows-99)%20==0)
        result=dict(y=y[rows],scored=m[rows],alternate=alt,rows=rows.astype(np.int16),base=base)
        for name,state in states.items():
            z=np.clip((f-state['mean'])/state['std'],-8,8);result[name]=(z@state['coef'][:456]+state['coef'][456]).astype(np.float32)
        p=folder/f'{g:05d}.npz';tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,p)
        if (i+1)%32==0 or i+1==len(missing):event('distilled_selection_predictions',groups=len(groups)-len(missing)+i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def select(states):
    folder=cache(states);names=list(states);blends=(0.,.25,.5,1.);total=np.zeros((len(names),4,2,6));alternate=np.zeros_like(total);reference=np.zeros((2,6));refalt=np.zeros_like(reference)
    for g in range(2,1873,4):
        with np.load(folder/f'{g:05d}.npz') as z:
            base=z['base'];y=z['y'];m=z['scored'];a=z['alternate'];reference+=moments(y[m],base[m]);refalt+=moments(y[a],base[a]);mapped=map_apply(base,CURVE,C18['blends'])
            for j,name in enumerate(names):
                for k,blend in enumerate(blends):
                    p=mapped.copy();p[:,1]=base[:,1]+np.float32(blend)*z[name];total[j,k]+=moments(y[m],p[m]);alternate[j,k]+=moments(y[a],p[a])
    ss=score(total);aa=score(alternate);ref=score(reference);floor=score(refalt);eligible=aa.mean(-1)>=floor.mean()-1e-12;objective=ss.mean(-1)
    j,k=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),objective.shape)
    config=dict(name=names[j],blend=blends[k],selection_score=float(objective[j,k]),improved_on_selection=bool(objective[j,k]>ref.mean()+1e-8),target_scores=ss[j,k].tolist(),alternate_target_scores=aa[j,k].tolist(),reference15_score=float(ref.mean()),calibration=C18,
        selection_rule='One of3FIT-only teacher distillations; t1shrinkage0/.25/.5/1; frozen t0curve;468valid%4==2; mean every20 floor at15',audit_rule='Freeze before936odd; no audit refit',public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));np.savez(RUN/'selection_moments.npz',official=total,alternate=alternate,reference=reference,reference_alternate=refalt)
    p=ROOT/'runs/v16_v17_selection_ranking.json';ranking=json.loads(p.read_text());ranking['ranking']=[r for r in ranking['ranking'] if r['version']!='submission20']+[dict(version='submission20',selection_score=config['selection_score'])];ranking['ranking'].sort(key=lambda r:r['selection_score'],reverse=True);p.write_text(json.dumps(ranking,indent=2))
    event('distilled_selection_frozen',**config);return config


def audit(states,config):
    if not config['improved_on_selection']:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No student selection gain'),indent=2));return
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True);fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()+(RUN/'fits.npz').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint),indent=2))
    with np.load(ROOT/'runs/v15_combined/audit_moments.npz') as z:groups=z['groups'];controls=z['moments']
    records=[];reader=Reader('valid');frozen=Frozen();start=time.perf_counter()
    for i,g in enumerate(groups):
        path=folder/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z:records.append(z['moments'])
            continue
        x,y,m=reader.read(int(g));alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt);f,e,base=frozen.extract(x,rows);pred=apply(f,base,states[config['name']],config['blend'])
        selected=np.asarray([moments(y[rows][keep],pred[keep]) for keep in (m[rows],alt[rows])]);parent=np.asarray([moments(y[rows][keep],base[keep]) for keep in (m[rows],alt[rows])]);np.testing.assert_allclose(score(parent),score(controls[i,:,0]),atol=2e-6,rtol=0)
        value=np.stack((selected,controls[i,:,0],controls[i,:,1]),axis=1);tmp=path.with_suffix('.tmp.npz');np.savez(tmp,moments=value);os.replace(tmp,path);records.append(value)
        if (i+1)%32==0 or i+1==len(groups):event('distilled_frozen_audit',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);ss=score(values.sum(0));rng=np.random.default_rng(202250);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=ss[:,0].mean(1)-ss[:,1].mean(1);gain14=ss[:,0].mean(1)-ss[:,2].mean(1)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(official=result(ss[0,0]),every20=result(ss[1,0]),parent15=result(ss[0,1]),parent15_every20=result(ss[1,1]),public14=result(ss[0,2]),public14_every20=result(ss[1,2]),official_gain_vs15=float(gain[0]),every20_gain_vs15=float(gain[1]),official_gain_vs14=float(gain14[0]),every20_gain_vs14=float(gain14[1]),paired_gain_interval95_vs15=ci[:,0].tolist(),audit_sequences=len(groups),quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and gain14[0]>0 and gain14[1]>=0 and ci[0,0]>0),public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False,limitation='Supplied validation repeatedly examined; local gains do not establish hidden/public0.67.')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('distilled_audit_complete',**report)


if __name__=='__main__':
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);states=candidates();p=RUN/'frozen_selection.json';config=json.loads(p.read_text()) if p.exists() else select(states)
    if not (RUN/'audit_report.json').exists():audit(states,config)
