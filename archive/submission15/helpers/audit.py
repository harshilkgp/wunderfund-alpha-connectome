"""Resumable frozen audit against public9, fast14 and joint11."""
from core import *
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    config=json.loads((RUN/'frozen_selection.json').read_text())
    if not config['improved_on_selection']:event('no_combined_selection_improvement');return
    if (RUN/'audit_report.json').exists():return
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()+b'combined-frozen-audit-v1').hexdigest();folder=RUN/'audit_cache';folder.mkdir(exist_ok=True);groups=np.arange(1,1873,2);records={}
    for g in groups:
        p=folder/f'{g:05d}.npz'
        if p.exists():
            with np.load(p) as z:assert str(z['fingerprint'].item())==fingerprint;records[int(g)]=z['moments']
    missing=[int(g) for g in groups if int(g) not in records];start=time.perf_counter()
    if missing:
        encoder=Encoder();forecasters=Forecasters(config);head=Head();head.load_state_dict(head_candidates()[config['head_state']]);head.eval()
        previous=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text());readers={}
        def prepare(g):
            torch.set_flush_denormal(True)
            if 'reader' not in readers:readers['reader']=Reader('valid')
            x,y,m=readers['reader'].read(g);alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt);return x,y[rows],m[rows],alt[rows],rows
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(prepare,missing[0])
            for i,g in enumerate(missing):
                x,y,m,alt,rows=future.result()
                if i+1<len(missing):future=pool.submit(prepare,missing[i+1])
                f=encoder.extract(x,rows);prior,public=forecasters.predict(x,rows)
                with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(public)).numpy()
                candidate=apply(raw,public,prior,config);fast=fast_apply(raw,public,previous)
                records[g]=np.asarray([[moments(y[keep],p[keep]) for p in (candidate,fast,prior,public)] for keep in (m,alt)])
                path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,moments=records[g],fingerprint=np.asarray(fingerprint));os.replace(tmp,path)
                if (i+1)%16==0 or i+1==len(missing):event('combined_frozen_audit',groups=len(groups)-len(missing)+i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray([records[int(g)] for g in groups]);scores=score(values.sum(0));rng=np.random.default_rng(152201);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(groups),len(groups))].sum(0));draws.append(np.stack([s[:,0].mean(1)-s[:,k].mean(1) for k in (1,2,3)]))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=np.stack([scores[:,0].mean(1)-scores[:,k].mean(1) for k in (1,2,3)])
    for model,foldername in ((2,'v11_joint'),(3,'v9_recurrent')):
        expected=json.loads((ROOT/'runs'/foldername/'audit_report.json').read_text())
        for domain,j in (('official',0),('every20',1)):np.testing.assert_allclose(scores[j,model],[expected[domain]['t0'],expected[domain]['t1']],atol=2e-7,rtol=0)
    previous=ROOT/'runs/v14_fast_head/audit_report.json'
    if previous.exists():
        expected=json.loads(previous.read_text())
        for domain,j in (('official',0),('every20',1)):np.testing.assert_allclose(scores[j,1],[expected[domain]['t0'],expected[domain]['t1']],atol=2e-7,rtol=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    report=dict(official=result(scores[0,0]),every20=result(scores[1,0]),fast14=result(scores[0,1]),fast14_every20=result(scores[1,1]),joint11=result(scores[0,2]),joint11_every20=result(scores[1,2]),public_model9=result(scores[0,3]),public_model9_every20=result(scores[1,3]),
      official_gain_vs_public9=float(gain[2,0]),every20_gain_vs_public9=float(gain[2,1]),official_gain_vs_fast14=float(gain[0,0]),every20_gain_vs_fast14=float(gain[0,1]),
      official_gain_vs_joint11=float(gain[1,0]),every20_gain_vs_joint11=float(gain[1,1]),paired_sequence_bootstrap_gain_interval95=ci[:,2,0].tolist(),
      gain_vs_fast14_interval95=ci[:,0,0].tolist(),gain_vs_joint11_interval95=ci[:,1,0].tolist(),audit_sequences=len(groups),
      quality_gate_passed=bool(np.all(gain>=-1e-12) and gain[2,0]>0 and ci[0,2,0]>0),
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False,
      limitation='Supplied validation repeatedly examined. Both parent states and combined settings frozen before this audit, but this is not a fresh hidden test.')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('combined_audit_complete',**report)


if __name__=='__main__':main()
