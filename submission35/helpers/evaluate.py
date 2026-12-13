"""Compare target1 specialists, then audit one complete frozen checkpoint."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission35.helpers.core import *
from submission31.helpers.core import Forecast as Baseline
from submission30.helpers.evaluate import stream,result
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import psutil


def raw(net,d):
    with torch.no_grad():return net(torch.from_numpy(d['q'].astype(np.float32)/128)).numpy()[:,1]


def select(nets,baseline):
    assert len(nets)==48;names=list(nets);options=[(n,b) for n in names for b in BLENDS]
    folder=RUN/'selection_predictions';folder.mkdir(exist_ok=True);hashes={}
    for name in names:
        mode,epoch_text,factor_text=name.split('_');epoch=int(epoch_text[5:]);hashes[name]=hashlib.sha256((RUN/f'{mode}_epoch_{epoch}.pt').read_bytes()).hexdigest()
    manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==hashes
    manifest.write_text(json.dumps(hashes,indent=2));missing=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    def initialize():torch.set_num_threads(1);torch.set_flush_denormal(True)
    with ThreadPoolExecutor(max_workers=4,initializer=initialize) as pool:
        for i,(g,d) in enumerate(stream(missing)):
            ref,_=baseline.features(d);saved={k:d[k] for k in ('base','y','scored','alternate')};saved['reference']=ref
            tasks={name:pool.submit(raw,net,d) for name,net in nets.items()}
            for name,task in tasks.items():saved[name]=task.result()
            np.savez(folder/f'{g:05d}.npz',**saved)
            if (i+1)%64==0 or i+1==len(missing):event('target1_specialist_selection_predictions',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    totals=np.zeros((len(options),2,2,6));refs=np.zeros((2,2,6))
    for g in range(2,1873,4):
        with np.load(folder/f'{g:05d}.npz') as loaded:z={k:loaded[k] for k in loaded.files}
        for di,key in enumerate(('scored','alternate')):refs[di]+=moments(z['y'][z[key]],z['reference'][z[key]])
        for oi,(name,blend) in enumerate(options):
            p=z['reference'].copy();p[:,1]=z['base'][:,1]+np.float32(blend)*z[name]
            for di,key in enumerate(('scored','alternate')):totals[oi,di]+=moments(z['y'][z[key]],p[z[key]])
    s=score(totals);r=score(refs);expected=json.loads((ROOT/'runs/v26_dense_neural/frozen_selection.json').read_text())
    np.testing.assert_allclose(r[0],expected['target_scores'],atol=2e-7,rtol=0);best=int(np.argmax(s[:,0].mean(1)));name,blend=options[best]
    mode,epoch_text,factor_text=name.split('_');config=dict(name=name,mode=mode,epoch=int(epoch_text[5:]),factor=float(factor_text[6:]),blend=blend,checkpoint_sha256=hashes[name],
        official=result(s[best,0]),public26=result(r[0]),selection_gain_vs_public26=float(s[best,0].mean()-r[0].mean()),
        every20=result(s[best,1]),public26_every20=result(r[1]),target0_unchanged=True,selection_sequences=468,
        candidates=[dict(name=n,blend=b,score=float(s[j,0].mean()),targets=s[j,0].tolist()) for j,(n,b) in enumerate(options)],
        audit_rule='One complete EMA checkpoint/blend frozen before936odd sequences; positive mean gain and paired95% interval',public_score=None,known_public_best=.65548)
    np.savez(RUN/'selection_moments.npz',moments=totals,reference=refs);(RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('target1_specialist_selection_frozen',**{k:v for k,v in config.items() if k!='candidates'});return config


def audit(nets,baseline,config):
    if config['selection_gain_vs_public26']<=1e-5:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No meaningful selection gain',audit_run=False,selection=config),indent=2));event('target1_specialist_rejected_on_selection');return
    path=RUN/f"{config['mode']}_epoch_{config['epoch']}.pt";assert hashlib.sha256(path.read_bytes()).hexdigest()==config['checkpoint_sha256']
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True);fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint)));net=nets[config['name']];missing=[g for g in range(1,1873,2) if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        ref,_=baseline.features(d);p=ref.copy();p[:,1]=d['base'][:,1]+np.float32(config['blend'])*raw(net,d)
        v=np.array([[moments(d['y'][d[key]],pred[d[key]]) for pred in (p,ref)] for key in ('scored','alternate')]);np.savez(folder/f'{g:05d}.npz',moments=v)
        if (i+1)%64==0 or i+1==len(missing):event('target1_specialist_frozen_audit',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in range(1,1873,2):
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    values=np.asarray(values);s=score(values.sum(0));gain=s[:,0].mean(1)-s[:,1].mean(1);old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1],[old['official'][k] for k in ('t0','t1')],atol=2e-7,rtol=0);rng=np.random.default_rng(310650);draws=[]
    for _ in range(2000):
        ss=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(ss[:,0].mean(1)-ss[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);report=dict(official=result(s[0,0]),public26=result(s[0,1]),every20=result(s[1,0]),public26_every20=result(s[1,1]),
        gain_vs_public26=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),validation_audit_sequences=936,quality_gate_passed=bool(gain[0]>0 and ci[0,0]>0),
        target0_unchanged=True,known_public_best=.65548,public_score=None,limitation='Historical validation reuse and inherited original-holdout exposure; specialist excludes selection/audit labels')
    np.savez(RUN/'audit_moments.npz',validation=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('target1_specialist_audit_complete',**report)
    if not report['quality_gate_passed']:(RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='Frozen audit did not establish positive gain',audit=report),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args();threadpool_limits(1)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    assert (RUN/'training_complete.json').exists();nets=models();baseline=Baseline();path=RUN/'frozen_selection.json';config=json.loads(path.read_text()) if path.exists() else select(nets,baseline)
    if args.audit:audit(nets,baseline,config)


if __name__=='__main__':main()
