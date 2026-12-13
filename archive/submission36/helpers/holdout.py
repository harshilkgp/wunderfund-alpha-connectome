"""Report the original unmasked holdout for the already frozen candidate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission36.helpers.core import *
from submission36.helpers.bundle import selected
from submission25.helpers.core import packed_cache
from submission23.helpers.core import fixed,DATA,OLD
from submission30.helpers.evaluate import result
from threadpoolctl import threadpool_limits
import psutil


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    config=json.loads((RUN/'frozen_selection.json').read_text());model=selected(config);forecast=Forecast();mean,std,coef=fixed()
    records=[r for r in json.loads((OLD/'cache_plan.json').read_text())['records'] if r['role']=='holdout']
    yy=np.load(DATA/'train_cache/y.npy',mmap_mode='r');folder=RUN/'original_holdout_cache';folder.mkdir(exist_ok=True)
    manifest=folder/'manifest.json';fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest()
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint)));start=time.perf_counter()
    for i,r in enumerate(records):
        path=folder/f"{r['group']:05d}.npz"
        if not path.exists():
            ix=np.arange(r['offset'],r['offset']+r['count']);f=packed_cache(ix);z=np.clip((f-mean)/std,-8,8)
            d=dict(q=np.rint(z*128).astype(np.int16),linear=(z@coef[:,:922].T+coef[:,922]).astype(np.float32),base=f[:,-2:])
            ref,h=forecast.features(d)
            with torch.no_grad():delta=model(torch.from_numpy(d['q'].astype(np.float32)/128)).numpy()
            pred=ref.copy();pred[:,0]=d['base'][:,0]+np.float32(config['old_weight'])*(ref[:,0]-d['base'][:,0])+np.float32(config['neural_blend'])*delta[:,0]
            pred[:,1]=d['base'][:,1]+np.float32(config['parent']['blend'])*delta[:,1];y=np.array(yy[ix])
            np.savez(path,moments=np.array([moments(y,p) for p in (pred,ref)]))
        if (i+1)%256==0 or i+1==len(records):event('regularized_hidden_original_holdout',groups=i+1,total=len(records),seconds=round(time.perf_counter()-start,1))
    values=[]
    for r in records:
        with np.load(folder/f"{r['group']:05d}.npz") as z:values.append(z['moments'])
    values=np.asarray(values);s=score(values.sum(0));old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())
    np.testing.assert_allclose(s[1],[old['original_holdout'][k] for k in ('t0','t1')],atol=2e-7,rtol=0)
    rng=np.random.default_rng(320671);draws=[]
    for _ in range(2000):
        ss=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(float(ss[0].mean()-ss[1].mean()))
    report=dict(candidate=result(s[0]),public26=result(s[1]),gain=float(s[0].mean()-s[1].mean()),paired_interval95=np.quantile(draws,[.025,.975]).tolist(),
        sequences=len(records),rows=sum(r['count'] for r in records),inherited_label_exposure=True,used_to_refit=False)
    np.savez(RUN/'original_holdout_moments.npz',moments=values);(RUN/'original_holdout_report.json').write_text(json.dumps(report,indent=2));event('regularized_hidden_original_report',**report)


if __name__=='__main__':main()
