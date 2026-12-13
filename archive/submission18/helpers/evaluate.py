"""Freeze shape/shrinkage on468groups, then audit from cached causal predictions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission18.helpers.core import *
from threadpoolctl import threadpool_limits


def select(curves):
    names=list(curves);blends=(.25,.5,1.);total=np.zeros((len(names),3,2,6));alternate=np.zeros_like(total);ref=np.zeros((2,6));refalt=np.zeros_like(ref)
    for i,g in enumerate(range(2,1873,4)):
        with np.load(ROOT/f'runs/v17_metric_readout/selection_cache/{g:05d}.npz') as z:
            base=z['base'];y=z['y'];m=z['scored'];a=z['alternate'];ref+=moments(y[m],base[m]);refalt+=moments(y[a],base[a])
            for j,name in enumerate(names):
                for k,blend in enumerate(blends):
                    p=apply(base,curves[name],[blend,blend]);total[j,k]+=moments(y[m],p[m]);alternate[j,k]+=moments(y[a],p[a])
        if (i+1)%64==0:event('monotonic_selection',groups=i+1,total=468)
    ss=score(total);aa=score(alternate);reference=score(ref);floor=score(refalt);choices=[]
    for j,name in enumerate(names):
        s=np.vstack((reference,ss[j]));a=np.vstack((floor,aa[j]));bb=(0.,)+blends
        eligible=(a[:,0,None]+a[None,:,1])/2>=floor.mean()-1e-12;objective=(s[:,0,None]+s[None,:,1])/2
        index=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),eligible.shape)
        choices.append(dict(name=name,blends=[bb[v] for v in index],selection_score=float(objective[index]),target_scores=[float(s[index[k],k]) for k in range(2)],alternate_target_scores=[float(a[index[k],k]) for k in range(2)]))
    best=max(choices,key=lambda v:v['selection_score']);config=dict(**best,improved_on_selection=bool(best['selection_score']>reference.mean()+1e-8),reference15_score=float(reference.mean()),reference15_target_scores=reference.tolist(),reference15_alternate_target_scores=floor.tolist(),candidates=choices,
        selection_rule='One complete fit-only curve pair; targetwise shrinkage0/.25/.5/1 on468valid%4==2; mean every20 floor at15',audit_rule='Freeze before reading936odd outcomes for this candidate; no refit on audit labels',public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));np.savez(RUN/'selection_moments.npz',official=total,alternate=alternate,reference=ref,reference_alternate=refalt)
    # Rank on selection only; don't use any new audit scores here.
    p=ROOT/'runs/v16_v17_selection_ranking.json';ranking=json.loads(p.read_text());ranking['ranking']=[r for r in ranking['ranking'] if r['version']!='submission18']+[dict(version='submission18',selection_score=config['selection_score'])]
    ranking['ranking'].sort(key=lambda r:r['selection_score'],reverse=True);p.write_text(json.dumps(ranking,indent=2))
    event('monotonic_selection_frozen',name=config['name'],score=config['selection_score'],improved=config['improved_on_selection']);return config


def audit(curves,config):
    if not config['improved_on_selection']:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No monotonic selection gain'),indent=2));return
    curve=curves[config['name']]
    with np.load(ROOT/'runs/v15_combined/audit_moments.npz') as z:groups=z['groups'];controls=z['moments']
    records=[]
    for i,g in enumerate(groups):
        with np.load(ROOT/f'runs/v16_conditional/audit_cache/{g:05d}.npz') as z:base=z['base'];y=z['y'];m=z['scored'];a=z['alternate']
        p=apply(base,curve,config['blends']);selected=np.asarray([moments(y[keep],p[keep]) for keep in (m,a)])
        records.append(np.stack((selected,controls[i,:,0],controls[i,:,1]),axis=1))
        if (i+1)%128==0:event('monotonic_frozen_audit',groups=i+1,total=len(groups))
    values=np.asarray(records);ss=score(values.sum(0));rng=np.random.default_rng(182250);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=ss[:,0].mean(1)-ss[:,1].mean(1);gain14=ss[:,0].mean(1)-ss[:,2].mean(1)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(official=result(ss[0,0]),every20=result(ss[1,0]),parent15=result(ss[0,1]),parent15_every20=result(ss[1,1]),public14=result(ss[0,2]),public14_every20=result(ss[1,2]),
        official_gain_vs15=float(gain[0]),every20_gain_vs15=float(gain[1]),official_gain_vs14=float(gain14[0]),every20_gain_vs14=float(gain14[1]),paired_gain_interval95_vs15=ci[:,0].tolist(),every20_paired_gain_interval95_vs15=ci[:,1].tolist(),audit_sequences=len(groups),
        quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and gain14[0]>0 and gain14[1]>=0 and ci[0,0]>0),public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False,
        limitation='Repeated supplied-validation reuse. A local gain does not establish hidden/public0.67.')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('monotonic_audit_complete',**report)


if __name__=='__main__':
    threadpool_limits(limits=1);curves=candidates();p=RUN/'frozen_selection.json';config=json.loads(p.read_text()) if p.exists() else select(curves)
    if not (RUN/'audit_report.json').exists():audit(curves,config)
