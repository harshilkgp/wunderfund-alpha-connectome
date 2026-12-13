"""Select boosting settings on468groups, then audit one frozen936group choice."""
from common import *
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from submission8.helpers.evaluate import moments,score,calibrate
from submission10.helpers.fast_calibration import calibration_moments
BUDGETS=(32,64,128,256);BLENDS=(0.,.125,.25,.5,.75,1.)
GRID=[(s,p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]


def models():return {name:[lgb.Booster(model_file=str(RUN/f'{name}_t{k}.txt')) for k in range(2)] for name in ('mse','correlation')}


def select():
    nets=models();definitions=[dict(objective=name,trees=budget,blend=blend,scale=s,power=p)
      for name in nets for budget in BUDGETS for blend in BLENDS for s,p in GRID]
    total=np.zeros((len(definitions),2,6));alternate=np.zeros_like(total);ref=np.zeros((2,6));refalt=np.zeros_like(ref)
    groups=range(2,1873,4);start=time.perf_counter()
    for index,g in enumerate(groups):
        with np.load(RUN/'selection_features'/f'{g:05d}.npz') as z:
            x=z['x'];y=z['y'];base=z['base'];mask=z['scored'];alt=z['alternate']
        ref+=moments(y[mask],base[mask]);refalt+=moments(y[alt],base[alt]);offset=0
        for name,nets_k in nets.items():
            cumulative=np.zeros_like(base,dtype=np.float64);previous=0
            for budget in BUDGETS:
                for k in range(2):cumulative[:,k]+=nets_k[k].predict(x,start_iteration=previous,num_iteration=budget-previous,raw_score=True,num_threads=2)
                previous=budget
                for blend in BLENDS:
                    pred=(base+blend*cumulative).astype(np.float32);mm=calibration_moments(y,pred,mask,alt)
                    total[offset:offset+15]+=mm[0];alternate[offset:offset+15]+=mm[1];offset+=15
        assert offset==len(definitions)
        if (index+1)%16==0 or index+1==len(groups):event('evaluation','boost_selection_ranking',groups=index+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    ss=score(total);aa=score(alternate);reference=score(ref);floor=score(refalt)
    expected=json.loads((ROOT/'runs/v10_spectral/frozen_selection.json').read_text())['control_selection_score']
    assert abs(float(reference.mean())-expected)<2e-7,(reference,expected)
    eligible=(aa[:,0,None]+aa[None,:,1])/2>=floor.mean()-1e-12
    mean_score=(ss[:,0,None]+ss[None,:,1])/2
    choice=np.unravel_index(np.argmax(np.where(eligible,mean_score,-np.inf)),eligible.shape)
    selected=[dict(**definitions[choice[k]],target=k,selection_score=float(ss[choice[k],k]),alternate_selection_score=float(aa[choice[k],k])) for k in range(2)]
    config=dict(name='latent_orderflow_boost',targets=selected,selection_score=float(np.mean([d['selection_score'] for d in selected])),
      alternate_selection_score=float(np.mean([d['alternate_selection_score'] for d in selected])),
      control_selection_score=float(reference.mean()),control_target_scores=reference.tolist(),control_alternate_target_scores=floor.tolist(),
      fitting_rule='640originalfit+469validfit%4==0;322048fitrows (every fourth of1288192cached seeded samples); frozen complete causal backbone contexts',
      selection_rule='All468valid groups%4==2; target settings jointly maximize mean WP subject to mean every20 at least public9; settings frozen before odd audit',
      audit_rule='936odd groups; no audit-based model/calibration changes',features=DIM,fingerprint=fingerprint(),public_score=None,requested_public_score=.67,requested_score_verified=False)
    config['improved_on_selection']=bool(config['selection_score']>config['control_selection_score']+1e-8)
    np.savez(RUN/'selection_moments.npz',official=total,alternate=alternate,reference=ref,reference_alternate=refalt)
    (RUN/'selection_grid.json').write_text(json.dumps(definitions,indent=2));(RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2))
    event('evaluation','boost_selection_frozen',**config);return config


def predict(x,base,config,nets):
    p=base.copy()
    for k,cfg in enumerate(config['targets']):
        correction=nets[cfg['objective']][k].predict(x,num_iteration=cfg['trees'],raw_score=True,num_threads=2) if cfg['blend'] else np.zeros(len(x))
        p[:,k]=(base[:,k]+cfg['blend']*correction).astype(np.float32)
    return calibrate(p,dict(scales=[v['scale'] for v in config['targets']],powers=[v['power'] for v in config['targets']]))


def audit(config):
    if not config['improved_on_selection']:event('evaluation','no_boost_selection_improvement');return
    import torch
    from submission12.helpers.core import Extractor,Reader
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    nets=models();engine=Extractor();reader_box={};groups=np.arange(1,1873,2);records=[];start=time.perf_counter()
    def prepare(g):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('valid')
        x,y,m=reader_box['reader'].read(int(g));alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
        return x,y[rows],m[rows],alt[rows],rows
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,groups[0])
        for i,g in enumerate(groups):
            x,y,mask,alt,rows=future.result()
            if i+1<len(groups):future=pool.submit(prepare,groups[i+1])
            latent,base=engine.extract(x,rows);f=np.column_stack((latent,orderflow_features(x,rows))).astype(np.float32);p=predict(f,base,config,nets)
            records.append([[moments(y[keep],q[keep]) for q in (p,base)] for keep in (mask,alt)])
            if (i+1)%16==0 or i+1==len(groups):event('evaluation','boost_frozen_audit',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);scores=score(values.sum(0));rng=np.random.default_rng(132204);draws=[]
    for _ in range(2000):
        sampled=score(values[rng.integers(0,len(groups),len(groups))].sum(0));draws.append(sampled[:,0].mean(1)-sampled[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=scores[:,0].mean(1)-scores[:,1].mean(1)
    expected=json.loads((ROOT/'runs/v9_recurrent/audit_report.json').read_text())
    for domain,j in (('official',0),('every20',1)):np.testing.assert_allclose(scores[j,1],[expected[domain]['t0'],expected[domain]['t1']],atol=2e-7,rtol=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    report=dict(official=result(scores[0,0]),every20=result(scores[1,0]),public_model9=result(scores[0,1]),public_model9_every20=result(scores[1,1]),
      official_gain_vs_public9=float(gain[0]),every20_gain_vs_public9=float(gain[1]),paired_sequence_bootstrap_gain_interval95=ci[:,0].tolist(),
      every20_paired_sequence_bootstrap_gain_interval95=ci[:,1].tolist(),audit_sequences=len(groups),
      quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and ci[0,0]>0),known_public_baseline=.65484,
      public_score=None,requested_public_score=.67,requested_score_verified=False,
      limitation='Supplied validation repeatedly examined; these local scores and sequence bootstrap intervals do not establish a hidden score0.67')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('evaluation','boost_audit_complete',**report)


if __name__=='__main__':
    threadpool_limits(limits=1,user_api='blas');path=RUN/'frozen_selection.json';cfg=json.loads(path.read_text()) if path.exists() else select()
    if not (RUN/'audit_report.json').exists():audit(cfg)
