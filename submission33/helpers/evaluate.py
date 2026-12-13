"""Select the ridge strength, then audit one frozen quadratic readout."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission33.helpers.core import *
from submission33.helpers.inputs import stream
from submission30.helpers.evaluate import result
from threadpoolctl import threadpool_limits
import psutil


def select(forecast,models):
    names=list(models);options=[(n,b) for n in names for b in BLENDS];folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    hashes={n:hashlib.sha256((RUN/f'{n}.npz').read_bytes()).hexdigest() for n in names};manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==hashes
    manifest.write_text(json.dumps(hashes,indent=2));missing=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        ref,_=forecast.features(d);h=d['f'];total=np.zeros((len(options),2,2,6));reference=np.zeros((2,2,6))
        for di,key in enumerate(('scored','alternate')):reference[di]=moments(d['y'][d[key]],ref[d[key]])
        for oi,(name,blend) in enumerate(options):
            p=apply(ref,h,models[name],blend)
            for di,key in enumerate(('scored','alternate')):total[oi,di]=moments(d['y'][d[key]],p[d[key]])
        np.savez(folder/f'{g:05d}.npz',moments=total,reference=reference)
        if (i+1)%64==0 or i+1==len(missing):event('hidden_cross_selection',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    total=np.zeros((len(options),2,2,6));reference=np.zeros((2,2,6))
    for g in range(2,1873,4):
        with np.load(folder/f'{g:05d}.npz') as z:total+=z['moments'];reference+=z['reference']
    s=score(total);r=score(reference);expected=json.loads((ROOT/'runs/v26_dense_neural/frozen_selection.json').read_text())
    np.testing.assert_allclose(r[0],expected['target_scores'],atol=2e-7,rtol=0)
    best=int(np.argmax(s[:,0].mean(1)));name,blend=options[best]
    config=dict(name=name,blend=blend,weights_sha256=hashes[name],official=result(s[best,0]),public26=result(r[0]),
        selection_gain_vs_public26=float(s[best,0].mean()-r[0].mean()),every20=result(s[best,1]),public26_every20=result(r[1]),
        candidates=[dict(name=n,blend=b,score=float(s[j,0].mean()),targets=s[j,0].tolist()) for j,(n,b) in enumerate(options)],
        target0_unchanged=True,selection_sequences=468,audit_rule='One frozen ridge/blend; positive mean gain and paired95% interval on936odd sequences',public_score=None,known_public_best=.65548)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('hidden_cross_selection_frozen',**{k:v for k,v in config.items() if k!='candidates'});return config


def audit(forecast,models,config):
    if config['selection_gain_vs_public26']<=1e-5:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No meaningful selection gain',audit_run=False,selection=config),indent=2));event('hidden_cross_rejected_on_selection');return
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True);fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint)));missing=[g for g in range(1,1873,2) if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    assert hashlib.sha256((RUN/f"{config['name']}.npz").read_bytes()).hexdigest()==config['weights_sha256']
    for i,(g,d) in enumerate(stream(missing)):
        ref,_=forecast.features(d);h=d['f'];p=apply(ref,h,models[config['name']],config['blend'])
        v=np.array([[moments(d['y'][d[key]],pred[d[key]]) for pred in (p,ref)] for key in ('scored','alternate')]);np.savez(folder/f'{g:05d}.npz',moments=v)
        if (i+1)%64==0 or i+1==len(missing):event('hidden_cross_frozen_audit',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in range(1,1873,2):
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    values=np.asarray(values);s=score(values.sum(0));gain=s[:,0].mean(1)-s[:,1].mean(1);old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1],[old['official'][k] for k in ('t0','t1')],atol=2e-7,rtol=0)
    rng=np.random.default_rng(310650);draws=[]
    for _ in range(2000):
        ss=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(ss[:,0].mean(1)-ss[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0)
    report=dict(official=result(s[0,0]),public26=result(s[0,1]),every20=result(s[1,0]),public26_every20=result(s[1,1]),
        gain_vs_public26=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),validation_audit_sequences=936,
        quality_gate_passed=bool(gain[0]>0 and ci[0,0]>0),target0_unchanged=True,known_public_best=.65548,public_score=None,
        limitation='Historical validation reuse and inherited original-holdout label exposure remain; this correction excludes selection/audit labels')
    np.savez(RUN/'audit_moments.npz',validation=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('hidden_cross_audit_complete',**report)
    if not report['quality_gate_passed']:(RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='Frozen audit did not establish positive gain',audit=report),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    assert (RUN/'training_complete.json').exists();models=weights();forecast=Forecast();path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select(forecast,models)
    if args.audit:audit(forecast,models,config)


if __name__=='__main__':main()
