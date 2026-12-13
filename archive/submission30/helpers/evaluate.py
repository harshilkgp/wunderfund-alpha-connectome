"""Audit the previously selected broad target0 forest with model26 target1."""
from pathlib import Path
import os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
import lightgbm as lgb
from submission28.helpers.core import head26,atomic_replace
from submission25.helpers.numeric import heaps,predict_selected
from submission8.helpers.evaluate import moments,score
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import psutil
RUN=ROOT/'runs/v30_broad_target0';RUN.mkdir(parents=True,exist_ok=True)
FEATURES=ROOT/'runs/v25_deep_residual/features'


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    p=RUN/'status.json';tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));atomic_replace(tmp,p,False)
    print(json.dumps(d),flush=True)


def read(g):
    with np.load(FEATURES/f'{g:05d}.npz') as z:return {k:z[k] for k in z.files}


def stream(groups):
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={i:pool.submit(read,g) for i,g in enumerate(groups[:4])}
        for i,g in enumerate(groups):
            d=tasks.pop(i).result()
            if i+4<len(groups):tasks[i+4]=pool.submit(read,groups[i+4])
            yield g,d


class Forecast:
    def __init__(self):
        old=[lgb.Booster(model_file=str(ROOT/f'runs/v23_shallow_residual/target{k}.txt')) for k in (0,1)]
        new=[lgb.Booster(model_file=str(ROOT/'runs/v25_deep_residual/broad_target0.txt')),old[1]]
        self.old=heaps(old,64);self.new=heaps(new,64);self.neural=head26()
    def predict(self,d):
        old=predict_selected(d['q'],d['linear'],*self.old,np.array([64,0],np.int64))
        new=predict_selected(d['q'],d['linear'],*self.new,np.array([64,0],np.int64))
        with torch.no_grad():nn=self.neural(torch.from_numpy(d['q'].astype(np.float32)/128)).numpy()
        ref=d['base']+.25*np.column_stack((old[:,0],nn[:,1]));pred=ref.copy();pred[:,0]=d['base'][:,0]+.25*new[:,0]
        return pred.astype(np.float32),ref.astype(np.float32)


def collect(forecast,groups,folder):
    folder.mkdir(exist_ok=True);missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        pred,ref=forecast.predict(d)
        values=np.array([[moments(d['y'][d[key]],p[d[key]]) for p in (pred,ref)] for key in ('scored','alternate')])
        np.savez(folder/f'{g:05d}.npz',moments=values)
        if (i+1)%64==0 or i+1==len(missing):event('broad_target0_predictions',population=folder.name,groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    return np.asarray(values)


def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    model=ROOT/'runs/v25_deep_residual/broad_target0.txt';model_sha=hashlib.sha256(model.read_bytes()).hexdigest()
    config=dict(name='broad_target0_64_blend0.25_with_public26_target1',family='broad',trees=64,blend=.25,
        model_sha256=model_sha,target1='Bit-exact confirmed model26',known_public_best=.65548,public_score=None,
        origin='Reuse the target0 component frozen in experiment25; no new model selection or training',
        decision_before_audit=True,audit_rule='Positive official mean gain with positive paired95% sequence-bootstrap interval; fixed candidate only')
    path=RUN/'frozen_selection.json'
    if path.exists():assert json.loads(path.read_text())['model_sha256']==model_sha
    else:path.write_text(json.dumps(config,indent=2))
    forecast=Forecast();valid=collect(forecast,list(range(2,1873,4)),RUN/'selection_cache');s=score(valid.sum(0))
    expected=json.loads((ROOT/'runs/v26_dense_neural/frozen_selection.json').read_text())
    np.testing.assert_allclose(s[0,1],expected['target_scores'],atol=2e-7,rtol=0)
    selection=dict(official=result(s[0,0]),public26=result(s[0,1]),gain=float(s[0,0].mean()-s[0,1].mean()),every20=result(s[1,0]))
    (RUN/'selection_report.json').write_text(json.dumps(selection,indent=2));event('broad_target0_selection_confirmed',**selection)
    if selection['gain']<=1e-5:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,selection=selection,audit_run=False),indent=2));return
    values=collect(forecast,list(range(1,1873,2)),RUN/'audit_cache');s=score(values.sum(0));gain=s[:,0].mean(1)-s[:,1].mean(1)
    old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1],[old['official'][k] for k in ('t0','t1')],atol=2e-7,rtol=0)
    rng=np.random.default_rng(300650);draws=[]
    for _ in range(2000):
        bs=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(bs[:,0].mean(1)-bs[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0)
    report=dict(official=result(s[0,0]),public26=result(s[0,1]),every20=result(s[1,0]),public26_every20=result(s[1,1]),
        gain_vs_public26=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),validation_audit_sequences=936,
        quality_gate_passed=bool(gain[0]>0 and ci[0,0]>0),known_public_best=.65548,public_score=None,
        limitation='Historical validation reuse and inherited original-holdout label exposure remain; this forest excludes selection/audit labels')
    np.savez(RUN/'audit_moments.npz',validation=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('broad_target0_audit_complete',**report)
    if not report['quality_gate_passed']:(RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='Frozen audit did not establish positive gain',audit=report),indent=2))


if __name__=='__main__':main()
