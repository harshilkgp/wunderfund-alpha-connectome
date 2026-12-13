"""Complementary target corrections: conditional16 for t1, monotonic18 for t0."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from submission8.helpers.evaluate import moments,score
RUN=ROOT/'runs/v19_complementary';RUN.mkdir(exist_ok=True,parents=True)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p);print(json.dumps(d),flush=True)


def freeze_and_audit():
    c16=json.loads((ROOT/'runs/v16_conditional/frozen_selection.json').read_text());c18=json.loads((ROOT/'runs/v18_monotonic/frozen_selection.json').read_text())
    assert c16['blends'][0]==0 and c18['blends'][1]==0
    baseline=float(c16['reference15_score']);selection=float(c16['selection_score']+c18['selection_score']-baseline)
    config=dict(name='conditional_t1_monotonic_t0',conditional=c16,calibration=c18,selection_score=selection,
                target_scores=[c18['target_scores'][0],c16['target_scores'][1]],alternate_target_scores=[c18['alternate_target_scores'][0],c16['alternate_target_scores'][1]],
                selection_rule='Compose complementary frozen target corrections:16onlychanges t1,18onlychanges t0; no new coefficient fitting; same468selection groups',
                audit_rule='Parents already audited on reused supplied validation; this combination is not a new independent holdout. No coefficients fitted to odd labels.',
                public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False)
    p=RUN/'frozen_selection.json'
    if p.exists():assert json.loads(p.read_text())==config
    else:p.write_text(json.dumps(config,indent=2))
    ranking_path=ROOT/'runs/v16_v17_selection_ranking.json';ranking=json.loads(ranking_path.read_text());ranking['ranking']=[r for r in ranking['ranking'] if r['version']!='submission19']+[dict(version='submission19',selection_score=selection)]
    ranking['ranking'].sort(key=lambda r:r['selection_score'],reverse=True);ranking_path.write_text(json.dumps(ranking,indent=2))
    with np.load(ROOT/'runs/v16_conditional/audit_moments.npz') as z:groups=z['groups'];values=z['moments'].copy()
    with np.load(ROOT/'runs/v18_monotonic/audit_moments.npz') as z:
        np.testing.assert_array_equal(groups,z['groups']);other=z['moments'];np.testing.assert_array_equal(values[:,:,1:],other[:,:,1:])
    conditional=values[:,:,0].copy();values[:,:,0,0]=other[:,:,0,0]
    ss=score(values.sum(0));rng=np.random.default_rng(192250);draws=[];against16=[]
    for _ in range(2000):
        ix=rng.integers(0,len(values),len(values));s=score(values[ix].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1));against16.append(s[:,0].mean(1)-score(conditional[ix].sum(0)).mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);ci16=np.quantile(against16,[.025,.975],axis=0);gain=ss[:,0].mean(1)-ss[:,1].mean(1);gain14=ss[:,0].mean(1)-ss[:,2].mean(1)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(official=result(ss[0,0]),every20=result(ss[1,0]),parent15=result(ss[0,1]),parent15_every20=result(ss[1,1]),public14=result(ss[0,2]),public14_every20=result(ss[1,2]),
        official_gain_vs15=float(gain[0]),every20_gain_vs15=float(gain[1]),official_gain_vs14=float(gain14[0]),every20_gain_vs14=float(gain14[1]),
        paired_gain_interval95_vs15=ci[:,0].tolist(),paired_gain_interval95_vs16=ci16[:,0].tolist(),audit_sequences=len(groups),
        quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and gain14[0]>0 and gain14[1]>=0 and ci[0,0]>0),public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False,
        limitation='Composition of previously examined parent audits; reused validation, not an independent hidden-test result. The small calibration gain versus16 may be uncertain.')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('complementary_audit_complete',**report);return config,report
