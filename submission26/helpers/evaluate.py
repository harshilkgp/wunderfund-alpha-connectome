"""Select a smooth correction while retaining the public23 forecast as a choice."""
from core import *
from threadpoolctl import threadpool_limits
from submission23.helpers.evaluate import Data
from submission25.helpers.core import packed_cache
from submission21.helpers.fast_features import FastEncoder
from submission21.helpers.evaluate import paired,result
from concurrent.futures import ThreadPoolExecutor
import psutil,argparse

FEATURES=ROOT/'runs/v25_deep_residual/features'
OLD_WEIGHTS=(0.,.5,1.)


def public23(g):
    with np.load(ROOT/f'runs/v23_shallow_residual/selection_cache/{g:05d}.npz') as z:
        return z['base']+np.array([.25,.125],np.float32)*(z['tree_focused_64']-z['base'])


def combine(base,prior,raw,config):
    return base+np.asarray(config['old_weights'],np.float32)*(prior-base)+np.asarray(config['blends'],np.float32)*raw


def select():
    nets=models();epochs=list(nets)
    options=[(old,a) for old in OLD_WEIGHTS for a in BLENDS]
    total=np.zeros((len(epochs),len(options),2,2,6));refs=np.zeros((2,2,6))
    folder=RUN/'selection_predictions';folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    for i,g in enumerate(range(2,1873,4)):
        with np.load(FEATURES/f'{g:05d}.npz') as z:d={k:z[k] for k in z.files}
        prior=public23(g)
        path=folder/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z:raws={e:z[str(e)] for e in epochs}
        else:
            q=torch.from_numpy(d['q'].astype(np.float32)/128)
            with torch.no_grad():raws={e:net(q).numpy() for e,net in nets.items()}
            np.savez(path,**{str(k):v for k,v in raws.items()})
        for di,key in enumerate(('scored','alternate')):
            keep=d[key];y=d['y'][keep]
            refs[di]+=moments(y,prior[keep])
            for ei,epoch in enumerate(epochs):
                for oi,(old,alpha) in enumerate(options):
                    pred=d['base']+np.float32(old)*(prior-d['base'])+np.float32(alpha)*raws[epoch]
                    total[ei,oi,di]+=moments(y,pred[keep])
        if (i+1)%64==0 or i+1==468:
            event('dense_neural_selection',groups=i+1,total=468,seconds=round(time.perf_counter()-start,1))
    s=score(total);ref=score(refs);choices=[]
    for ei,epoch in enumerate(epochs):
        for o0 in range(len(options)):
            for o1 in range(len(options)):
                targets=[s[ei,o0,0,0],s[ei,o1,0,1]]
                choices.append(dict(epoch=epoch,old_weights=[options[o0][0],options[o1][0]],
                                    blends=[options[o0][1],options[o1][1]],target_scores=targets,
                                    alternate_target_scores=[s[ei,o0,1,0],s[ei,o1,1,1]],
                                    selection_score=float(np.mean(targets))))
    best=max(choices,key=lambda d:d['selection_score'])
    best.update(selection_gain_vs_public23=best['selection_score']-float(ref[0].mean()),
                public23_selection=result(ref[0]),public23_every20=result(ref[1]),selection_sequences=468,
                minimum_selection_gain=.0003,public_score=None,known_public_best=.65534,
                selection_rule='One EMA epoch1/2/3/4; per-target old correction weight0/.5/1 and neural blend0/.125/.25/.5/.75/1; official scored objective',
                audit_rule='Freeze before936odd validation scores; official gain>.0003 and paired95% interval positive; unmasked diagnostics reported')
    np.savez(RUN/'selection_moments.npz',moments=total,reference=refs)
    (RUN/'frozen_selection.json').write_text(json.dumps(best,indent=2));event('dense_neural_selection_frozen',**best)
    return best


class Inputs:
    def __init__(self):self.data=Data();self.mean,self.std,self.coef=fixed()
    def valid(self,g):
        path=FEATURES/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z:return {k:z[k] for k in z.files}
        f,base,y,masks,rows=self.data.valid(g)
        z=np.clip((f-self.mean)/self.std,-8,8)
        d=dict(q=np.rint(z*128).astype(np.int16),linear=(z@self.coef[:,:DIM].T+self.coef[:,DIM]).astype(np.float32),
               base=base,y=y,scored=masks[0],alternate=masks[1])
        tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**d);atomic_replace(tmp,path)
        return d
    def original(self,item):
        a=item['offset'];b=a+item['count'];f=packed_cache(np.arange(a,b));base=f[:,-2:]
        z=np.clip((f-self.mean)/self.std,-8,8)
        yy=np.load(DATA/'train_cache/y.npy',mmap_mode='r');y=np.array(yy[a:b],copy=True);yy._mmap.close()
        return dict(q=np.rint(z*128).astype(np.int16),base=base,y=y,
                    linear=(z@self.coef[:,:DIM].T+self.coef[:,DIM]).astype(np.float32),
                    scored=np.ones(b-a,bool),alternate=np.ones(b-a,bool))


def audit(config):
    if config['selection_gain_vs_public23']<.0003 and not config.get('audit_small_gain_exception'):
        event('dense_neural_rejected_on_selection',gain=config['selection_gain_vs_public23']);return
    net=models()[config['epoch']];inputs=Inputs()
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest()
    manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==digest
    manifest.write_text(json.dumps(dict(fingerprint=digest)))
    # Recover exact public23 predictions only on the selected rows. Numeric
    # trees avoid running the heavy backbone twice; their sums are checked.
    import lightgbm as lgb
    from submission25.helpers.numeric import heaps,predict_selected
    boosters=[lgb.Booster(model_file=str(ROOT/f'runs/v23_shallow_residual/target{k}.txt')) for k in (0,1)]
    arrays=heaps(boosters,64)
    def collect(d,source,g):
        q=d['q'].astype(np.float32)/128
        mean,std,coef=fixed()
        if 'linear' in d:linear=d['linear']
        else:linear=(q@coef[:,:DIM].T+coef[:,DIM]).astype(np.float32)
        olddelta=predict_selected(d['q'],linear,*arrays,np.array([64,64],np.int64))
        prior=d['base']+np.array([.25,.125],np.float32)*olddelta
        with torch.no_grad():raw=net(torch.from_numpy(q)).numpy()
        pred=combine(d['base'],prior,raw,config)
        values=np.asarray([[moments(d['y'][d[key]],p[d[key]]) for p in (pred,prior)] for key in ('scored','alternate')])
        with np.load(ROOT/f'runs/v23_shallow_residual/audit_cache/{source}_{g:05d}.npz') as z:old=z['moments']
        np.testing.assert_allclose(values[:,1],old[:,0],atol=.05,rtol=2e-6)
        return values
    groups=[g for g in range(1,1873,2) if not (folder/f'valid_{g:05d}.npz').exists()]
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending={i:pool.submit(inputs.valid,g) for i,g in enumerate(groups[:6])}
        for i,g in enumerate(groups):
            d=pending.pop(i).result()
            if i+6<len(groups):pending[i+6]=pool.submit(inputs.valid,groups[i+6])
            np.savez(folder/f'valid_{g:05d}.npz',moments=collect(d,'valid',g))
            if (i+1)%64==0 or i+1==len(groups):event('dense_neural_frozen_audit',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    plan=json.loads((OLD/'cache_plan.json').read_text())
    holdout=[r for r in plan['records'] if r['role']=='holdout']
    for i,item in enumerate(holdout):
        g=item['group'];path=folder/f'train_{g:05d}.npz'
        if not path.exists():np.savez(path,moments=collect(inputs.original(item),'train',g))
        if (i+1)%256==0 or i+1==len(holdout):event('dense_neural_original_holdout',groups=i+1,total=len(holdout))
    values=[]
    for source,ids in (('valid',range(1,1873,2)),('train',[r['group'] for r in holdout])):
        subset=[]
        for g in ids:
            with np.load(folder/f'{source}_{g:05d}.npz') as z:subset.append(z['moments'])
        values.append(np.asarray(subset))
    valid,original=values;s,ci=paired(valid,260270);h,hci=paired(original,260271)
    expected=json.loads((ROOT/'runs/v23_shallow_residual/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1],[expected['official'][k] for k in ('t0','t1')],atol=2e-7,rtol=0)
    gain=s[:,0].mean(1)-s[:,1].mean(1)
    report=dict(official=result(s[0,0]),public23=result(s[0,1]),every20=result(s[1,0]),public23_every20=result(s[1,1]),
                gain_vs_public23=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),
                original_holdout=result(h[0,0]),original_holdout_public23=result(h[0,1]),
                original_holdout_gain=float(h[0,0].mean()-h[0,1].mean()),original_holdout_interval95=hci[:,0].tolist(),
                quality_gate_passed=bool(gain[0]>(0. if config.get('audit_small_gain_exception') else .0003) and ci[0,0]>0),validation_audit_sequences=936,original_holdout_sequences=1061,
                public_score=None,known_public_best=.65534,
                limitation='Supplied validation reused previously; inherited GRU/readouts used original holdout labels; new head excludes selection/audit groups')
    np.savez(RUN/'audit_moments.npz',validation=valid,original_holdout=original)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('dense_neural_audit_complete',**report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,10,12,14) if v in p.cpu_affinity()])
    path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select()
    if args.audit:
        FastEncoder().extract(np.zeros((1,112),np.float32),np.array([0],np.int64));audit(config)


if __name__=='__main__':main()
