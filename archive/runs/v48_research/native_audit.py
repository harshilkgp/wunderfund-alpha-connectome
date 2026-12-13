"""Run the actual causal kernel through every row of the frozen audit split."""
from common import *
from verify import load_native,check_manifest,STAGE
from innovation_data import Reader
from numba import njit
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from queue import SimpleQueue
from audit import intervals
import psutil,threading


@njit(nogil=True)
def rollout(x,kernel):
    # The Python callback has already processed row0 and reset sequence state.
    out=np.empty((len(x),2),np.float32);out[0]=kernel.result
    for j in range(1,len(x)):
        kernel.advance(x[j],j);out[j]=kernel.result
    return out


def main():
    manifest=check_manifest()
    fingerprint=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
    folder=RUN/'native_audit_cache'/fingerprint[:12];folder.mkdir(parents=True,exist_ok=True)
    path=folder/'manifest.json'
    if path.exists():assert json.loads(path.read_text())['payload_fingerprint']==fingerprint
    else:write(path,dict(payload_fingerprint=fingerprint,selection_frozen=True,retuning=False))
    first=load_native(STAGE,'native_audit48')
    with np.load(RUN/'isolation_inputs.npz') as z:xx=z['x'];expected=z['expected']
    first.predict(SimpleNamespace(seq_ix=489999,step_in_seq=0,need_prediction=False,state=xx[0]))
    actual=rollout(xx,first.kernel)
    np.testing.assert_array_equal(actual[99:],expected[99:])
    write(RUN/'native_rollout_parity.json',dict(rows=len(xx),actual_callback_vs_compiled_sequence='bitexact_after_warmup'))
    pool_models=SimpleQueue()
    pool_models.put(first)
    for _ in range(3):pool_models.put(type(first)())
    local=threading.local();reader=Reader('valid')
    groups=list(range(1,1873,2));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    start=time.perf_counter()

    def work(g,x,y,mask):
        torch.set_flush_denormal(False)
        if not hasattr(local,'root'):local.root=RootForecast()
        net=pool_models.get()
        try:
            net.predict(SimpleNamespace(seq_ix=g,step_in_seq=0,need_prediction=False,state=x[0]))
            pred=rollout(x,net.kernel)
            assert np.isfinite(pred[99:]).all()
        finally:pool_models.put(net)
        alt=(np.arange(len(x))>=99)&((np.arange(len(x))-99)%20==0)
        scored=mask&(np.arange(len(x))>=99)
        with np.load(FEATURES/f'{g:05d}.npz') as z:d={k:z[k] for k in z.files}
        rows=np.flatnonzero(mask|alt)
        np.testing.assert_array_equal(y[rows],d['y'])
        ref,_,_=local.root.predict(d)
        mm=np.array([[moments(y[scored],pred[scored]),moments(d['y'][d['scored']],ref[d['scored']])],
            [moments(y[alt],pred[alt]),moments(d['y'][d['alternate']],ref[d['alternate']])]])
        np.savez(folder/f'{g:05d}.npz',moments=mm,rows=len(x),scored_rows=int(scored.sum()))
        return g

    with ThreadPoolExecutor(max_workers=4) as pool:
        def submit(i):
            g=missing[i];x,y,mask=reader.read(g)
            return pool.submit(work,g,x,y,mask)
        pending={i:submit(i) for i in range(min(8,len(missing)))}
        for i in range(len(missing)):
            pending.pop(i).result()
            if i+8<len(missing):pending[i+8]=submit(i+8)
            if (i+1)%32==0 or i+1==len(missing):
                event('native_frozen_audit',groups=i+1,total=len(missing),processed_rows=(i+1)*20000,
                    seconds=round(time.perf_counter()-start,1))
    values=[];scored_count=0
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments']);scored_count+=int(z['scored_rows'])
    values=np.array(values);ss=score(values.sum(0));ci=intervals(values,481030)
    prior=json.loads((RUN/'audit_report.json').read_text())
    np.testing.assert_allclose(ss[0,1],[prior['reference42'][k] for k in ('t0','t1')],atol=2e-7,rtol=0)
    conversion=ss[0,0]-[prior['official'][k] for k in ('t0','t1')]
    assert abs(conversion).max()<2e-6,conversion
    gain=ss[:,0].mean(-1)-ss[:,1].mean(-1)
    report=dict(official=result(ss[0,0]),reference42=result(ss[0,1]),every20=result(ss[1,0]),reference42_every20=result(ss[1,1]),
        gain_vs42=float(gain[0]),every20_gain_vs42=float(gain[1]),paired_interval95_vs42=ci[:,0].tolist(),
        full_context_rows=len(groups)*20000,scored_rows=scored_count,sequences=len(groups),
        callback_kernel_parity='bitexact20k_after_warmup',target_score_delta_from_offline_reference=conversion.tolist(),
        quality_gate_passed=bool(gain[0]>0 and ci[0,0]>0 and gain[1]>=-.0002),payload_fingerprint=fingerprint,
        limitation='Historical validation reuse; baseline moments use the independent offline42 reference; public gains and Linux runtime unmeasured',
        retuning=False,public_score=None)
    assert report['quality_gate_passed'],'Native audit did not pass the frozen quality gate'
    np.savez(RUN/'native_audit_moments.npz',moments=values)
    write(RUN/'native_audit_report.json',report);event('native_audit_complete',**report)


if __name__=='__main__':
    setup(1);torch.set_flush_denormal(False)
    p=psutil.Process();allowed=p.cpu_affinity();p.cpu_affinity([i for i in (0,2,4,6,8) if i in allowed])
    main()
