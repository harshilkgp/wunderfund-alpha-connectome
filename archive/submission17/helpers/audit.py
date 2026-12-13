"""Audit a frozen compact readout, reusing16's causal component cache."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission17.helpers.core import *
from submission16.helpers.core import Frozen
from threadpoolctl import threadpool_limits
import psutil


def component_cache(path):
    deadline=time.monotonic()+10
    while True:
        try:
            with np.load(path) as z:
                keys=('basis','prior','base','y','scored','alternate')
                return {k:z[k] for k in keys} if all(k in z.files for k in keys) else None
        except PermissionError:
            # Windows can briefly deny reads immediately after a producer's
            # atomic rename (including indexer/antivirus sharing locks).
            if time.monotonic()>=deadline:raise
            time.sleep(.1)


def producer_active():
    p=ROOT/'runs/v16_conditional/workflow_status.json'
    if not p.exists():return False
    status=json.loads(p.read_text())
    if status.get('phase')!='running' or status.get('script')!='evaluate.py':return False
    try:return 'submission16' in ' '.join(psutil.Process(status['pid']).cmdline())
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text())
    if not config['improved_on_selection']:
        (RUN/'final_outcome.json').write_text(json.dumps(dict(quality_gate_passed=False,reason='No selection gain; retain existing candidate'),indent=2));event('metric_readout_not_selected');return
    if (RUN/'audit_report.json').exists():return
    states=candidates();coef=decoded_candidate(states[config['name']]);folder=RUN/'audit_cache';folder.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()+(RUN/'fits.npz').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint),indent=2))
    with np.load(ROOT/'runs/v15_combined/audit_moments.npz') as z:groups=z['groups'];controls=z['moments']
    np.testing.assert_array_equal(groups,np.arange(1,1873,2));reader=None;frozen=None;records=[];reused=0;start=time.perf_counter()
    for i,g in enumerate(groups):
        path=folder/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z:records.append(z['moments'])
            continue
        source=ROOT/f'runs/v16_conditional/audit_cache/{g:05d}.npz'
        # Cooperate with the already running audit instead of repeating GRUs.
        deadline=time.monotonic()+60
        while not source.exists() and producer_active() and time.monotonic()<deadline:time.sleep(1)
        cached=False
        if source.exists():
            z=component_cache(source)
            if z is not None:
                basis=z['basis'];prior=z['prior'];base=z['base'];y=z['y'];m=z['scored'];alt=z['alternate'];cached=True;reused+=1
        if not cached:
            if reader is None:reader=Reader('valid');frozen=Frozen()
            x,full_y,mask=reader.read(int(g));alternate=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(mask|alternate)
            f,e,base=frozen.extract(x,rows);basis=np.column_stack((f[:,432:448],e[:,4:6])).astype(np.float32);prior=frozen.last_prior
            y=full_y[rows];m=mask[rows];alt=alternate[rows]
        p=numpy_apply(basis,prior,coef,config['blends'])
        selected=np.asarray([moments(y[keep],p[keep]) for keep in (m,alt)]);parent=np.asarray([moments(y[keep],base[keep]) for keep in (m,alt)])
        np.testing.assert_allclose(score(parent),score(controls[i,:,0]),atol=2e-6,rtol=0)
        value=np.stack((selected,controls[i,:,0],controls[i,:,1]),axis=1)
        tmp=path.with_suffix('.tmp.npz');np.savez(tmp,moments=value);os.replace(tmp,path);records.append(value)
        if (i+1)%16==0 or i+1==len(groups):event('metric_readout_frozen_audit',groups=i+1,total=len(groups),reused_component_sequences=reused,seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);ss=score(values.sum(0));rng=np.random.default_rng(172250);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=ss[:,0].mean(1)-ss[:,1].mean(1);gain14=ss[:,0].mean(1)-ss[:,2].mean(1)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(official=result(ss[0,0]),every20=result(ss[1,0]),parent15=result(ss[0,1]),parent15_every20=result(ss[1,1]),public14=result(ss[0,2]),public14_every20=result(ss[1,2]),
                official_gain_vs15=float(gain[0]),every20_gain_vs15=float(gain[1]),official_gain_vs14=float(gain14[0]),every20_gain_vs14=float(gain14[1]),
                paired_gain_interval95_vs15=ci[:,0].tolist(),every20_paired_gain_interval95_vs15=ci[:,1].tolist(),audit_sequences=len(groups),
                quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and gain14[0]>0 and gain14[1]>=0 and ci[0,0]>0),public_score=None,known_public_best=.65510,requested_public_score=.67,requested_score_verified=False,
                limitation='Supplied validation repeatedly used across experiments; local score is not hidden/public0.67.')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('metric_readout_audit_complete',**report)


if __name__=='__main__':main()
