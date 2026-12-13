"""Select on 468 sequences, then audit validation and original holdout."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import *
from submission21.helpers.fast_features import FastEncoder
from submission14.helpers.evaluate import apply as apply14
from submission12.helpers.core import Extractor
from submission14.helpers.core import Head
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import threading

BLENDS=(0.,.05,.1,.2,.35,.5)
C14=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text())


def fingerprint(states):
    h=hashlib.sha256(json.dumps(dict(blends=BLENDS,c14_name=C14['name'])).encode())
    for name,state in states.items():
        h.update(name.encode())
        for k,v in state.items():h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()


def nets(states):
    result={}
    for name,state in states.items():
        model=make_net(name.split('_')[0]);model.load_state_dict(state);model.eval();result[name]=model
    return result


def apply(raw,base,config):
    return (base+np.asarray(config['blends'],np.float32)*(raw-base)).astype(np.float32)


def selection_cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    manifest=folder/'manifest.json';digest=fingerprint(states)
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==digest
    manifest.write_text(json.dumps(dict(fingerprint=digest,candidates=list(states)),indent=2))
    groups=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()]
    if not groups:return folder
    models=nets(states);local=threading.local();start=time.perf_counter()
    def prepare(g):
        torch.set_flush_denormal(True)
        if not hasattr(local,'reader'):local.reader=Reader('valid');local.encoder=FastEncoder()
        with np.load(ROOT/f'runs/v14_fast_head/selection_cache/{g:05d}.npz') as z:
            d={k:z[k].copy() for k in ('rows','y','scored','alternate')}
            d['base']=apply14(z[C14['name']],z['base'],C14)
        x,y,m=local.reader.read(g);rows=d['rows'].astype(np.int64)
        np.testing.assert_array_equal(y[rows],d['y']);np.testing.assert_array_equal(m[rows],d['scored'])
        return d,local.encoder.extract(x,rows)
    with ThreadPoolExecutor(max_workers=2) as pool:
        todo={i:pool.submit(prepare,g) for i,g in enumerate(groups[:4])}
        for i,g in enumerate(groups):
            d,f=todo.pop(i).result()
            if i+4<len(groups):todo[i+4]=pool.submit(prepare,groups[i+4])
            xx=torch.from_numpy(f)
            with torch.no_grad():
                for name,model in models.items():d[name]=model(xx).numpy()
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**d);os.replace(tmp,path)
            if (i+1)%32==0 or i+1==len(groups):event('broad_head_selection_predictions',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def select(states):
    folder=selection_cache(states);names=list(states)
    total=np.zeros((len(names),len(BLENDS),2,2,6));standalone=np.zeros((len(names),2,2,6))
    for i,g in enumerate(range(2,1873,4)):
        with np.load(folder/f'{g:05d}.npz') as z:
            y=z['y'];base=z['base']
            for j,name in enumerate(names):
                raw=z[name]
                for di,key in enumerate(('scored','alternate')):
                    keep=z[key];standalone[j,di]+=moments(y[keep],raw[keep])
                    for bi,a in enumerate(BLENDS):
                        p=base+np.float32(a)*(raw-base)
                        total[j,bi,di]+=moments(y[keep],p[keep])
        if (i+1)%64==0:event('broad_head_selection_moments',groups=i+1,total=468)
    ss=score(total);ref=ss[0,0];choices=[]
    for j,name in enumerate(names):
        s=ss[j,:,0];a=ss[j,:,1]
        eligible=(a[:,0,None]+a[None,:,1])/2>=ref[1].mean()-1e-12
        objective=(s[:,0,None]+s[None,:,1])/2
        ix=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),eligible.shape)
        choices.append(dict(name=name,family=name.split('_')[0],blends=[BLENDS[v] for v in ix],
                            selection_score=float(objective[ix]),target_scores=[float(s[ix[k],k]) for k in (0,1)],
                            alternate_target_scores=[float(a[ix[k],k]) for k in (0,1)],
                            standalone_scores=score(standalone[j]).tolist()))
    best=max(choices,key=lambda d:d['selection_score'])
    gain=best['selection_score']-float(ref[0].mean())
    config=dict(**best,selection_gain_vs_public14=gain,improved_on_selection=bool(gain>.0003),
                public14_selection_score=float(ref[0].mean()),public14_target_scores=ref[0].tolist(),
                public14_alternate_target_scores=ref[1].tolist(),candidates=choices,
                selection_rule='One complete family/checkpoint; target blends0/.05/.1/.2/.35/.5; mean every20 floor at14; no additional calibration',
                selection_sequences=468,audit_rule='Frozen before936odd validation and1061original holdout; no audit refit',
                known_public_best=.65510,public_score=None,requested_score_verified=False)
    np.savez(RUN/'selection_moments.npz',moments=total,standalone=standalone)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('broad_head_selection_frozen',name=best['name'],blends=best['blends'],score=best['selection_score'],gain=gain,improved=config['improved_on_selection'])
    return config


def public14_head():
    model=Head();s=torch.load(ROOT/'runs/v14_fast_head/orthogonal_epoch_5.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(s['ema']);model.eval();return model


def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))


def paired(values,seed):
    scores=score(values.sum(0));rng=np.random.default_rng(seed);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0))
        draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    return scores,np.quantile(draws,[.025,.975],axis=0)


def audit(states,config,prepare_override=None,workers=2):
    if not config['improved_on_selection'] and not config.get('audit_near_threshold_exception'):
        d=dict(quality_gate_passed=False,reason='Selection gain did not exceed0.0003; preserve public14',public_score=None)
        (RUN/'final_outcome.json').write_text(json.dumps(d,indent=2));event('broad_head_rejected_on_selection',**d);return
    model=make_net(config['family']);model.load_state_dict(states[config['name']]);model.eval()
    oldhead=public14_head();local=threading.local();start=time.perf_counter()
    plan=json.loads((RUN/'cache_plan.json').read_text());holdout=[r for r in plan['records'] if r['role']=='holdout']
    items=[dict(source='valid',group=g,role='validation') for g in range(1,1873,2)]+holdout
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==digest
    manifest.write_text(json.dumps(dict(fingerprint=digest),indent=2))
    missing=[r for r in items if not (folder/f"{r['source']}_{r['group']:05d}.npz").exists()]
    def prepare(item):
        if prepare_override is not None:return prepare_override(item)
        torch.set_flush_denormal(True)
        if not hasattr(local,'readers'):
            local.readers={};local.encoder=FastEncoder();local.base=Extractor()
        source=item['source'];g=item['group']
        if source not in local.readers:local.readers[source]=Reader(source)
        x,y,m=local.readers[source].read(g)
        if source=='valid':
            alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
            masks=(m[rows],alt[rows])
        else:
            seed=plan['seed']+g;rows=np.sort(np.random.default_rng(seed).choice(np.arange(99,20000),item['count'],replace=False))
            masks=(np.ones(len(rows),bool),np.ones(len(rows),bool))
        f=local.encoder.extract(x,rows);_,base9=local.base.extract(x,rows)
        return f,base9,y[rows],masks
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ahead=workers*2
        todo={i:pool.submit(prepare,item) for i,item in enumerate(missing[:ahead])}
        for i,item in enumerate(missing):
            f,base9,y,masks=todo.pop(i).result()
            if i+ahead<len(missing):todo[i+ahead]=pool.submit(prepare,missing[i+ahead])
            with torch.no_grad():
                xx=torch.from_numpy(f);raw=model(xx).numpy()
                if config.get('residual_mode'):
                    base=base9;pred=base+np.asarray(config['blends'],np.float32)*raw
                else:
                    raw14=oldhead(xx,torch.from_numpy(base9)).numpy()
                    base=apply14(raw14,base9,C14);pred=apply(raw,base,config)
            values=np.asarray([[moments(y[keep],p[keep]) for p in (pred,base)] for keep in masks])
            path=folder/f"{item['source']}_{item['group']:05d}.npz";tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,moments=values);os.replace(tmp,path)
            if (i+1)%32==0 or i+1==len(missing):event('broad_head_frozen_audit',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    arrays=[]
    for source,groups in (('valid',list(range(1,1873,2))),('train',[r['group'] for r in holdout])):
        vals=[]
        for g in groups:
            with np.load(folder/f'{source}_{g:05d}.npz') as z:vals.append(z['moments'])
        arrays.append(np.asarray(vals))
    validation,original=arrays
    s,ci=paired(validation,210260);h,hci=paired(original,210261)
    expected=json.loads((ROOT/'runs/v14_fast_head/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1],[expected['official']['t0'],expected['official']['t1']],atol=2e-7,rtol=0)
    gain=s[:,0].mean(1)-s[:,1].mean(1);hg=h[:,0].mean(1)-h[:,1].mean(1)
    passed=bool(gain[0]>.0003 and gain[1]>=0 and ci[0,0]>0 and hg[0]>=0 and hci[0,0]>0)
    report=dict(official=result(s[0,0]),every20=result(s[1,0]),public14=result(s[0,1]),public14_every20=result(s[1,1]),
                gain_vs_public14=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),
                original_holdout=result(h[0,0]),original_holdout_public14=result(h[0,1]),
                original_holdout_gain=float(hg[0]),original_holdout_interval95=hci[:,0].tolist(),
                validation_audit_sequences=936,original_holdout_sequences=1061,quality_gate_passed=passed,
                public_score=None,requested_public_score=.67,requested_score_verified=False,
                limitation='Supplied validation reused in earlier work; inherited GRU/readout used original holdout labels. This new head and spectral encoder did not.')
    np.savez(RUN/'audit_moments.npz',validation=validation,original_holdout=original)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('broad_head_audit_complete',**report)


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    import psutil
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:p.cpu_affinity(cores)
    # Compile one native signature before using independent feature workers.
    FastEncoder().extract(np.zeros((1,112),np.float32),np.asarray([0],np.int64))
    states=candidates()
    expected_count=24 if json.loads((RUN/'propensity_report.json').read_text())['enabled'] else 16
    assert len(states)==expected_count,len(states)
    path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select(states)
    audit(states,config)


if __name__=='__main__':main()
