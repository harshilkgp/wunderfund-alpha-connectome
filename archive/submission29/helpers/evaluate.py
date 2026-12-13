"""Select one complete CNN checkpoint before evaluating the frozen audit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission29.helpers.core import *
from submission28.helpers.prepare import Frozen
from submission25.helpers.numeric import heaps,predict_selected
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import threading,psutil,argparse,lightgbm as lgb


def candidates():
    result={}
    for mode in ('backbone','joint'):
        for epoch in (1,2,3):
            path=RUN/f'{mode}_epoch_{epoch}.pt'
            if not path.exists():continue
            state=torch.load(path,map_location='cpu',weights_only=False)['ema']
            for factor in (.5,1.):
                net=Adapter(mode);original=net.state_dict()
                net.load_state_dict({k:original[k]+factor*(state[k]-original[k]) for k in state});net.eval()
                result[f'{mode}_epoch{epoch}_weight{factor:g}']=net
    return result


class Inputs:
    def __init__(self):self.reader=Reader('valid');self.local=threading.local()
    def read(self,g):
        x,y,m=self.reader.read(g)
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        return x,y,m,alt,np.flatnonzero(m|alt)
    def extract(self,g,raw):
        torch.set_flush_denormal(True)
        old=BASE/f'valid_inputs/{g:05d}.npz';cnnpath=RUN/f'valid_cnn/{g:05d}.npz'
        if raw is not None:x,y,m,alt,rows=raw
        if old.exists():
            with np.load(old) as z:d={k:z[k] for k in z.files if k!='h3'}
        else:
            if not hasattr(self.local,'frozen'):self.local.frozen=Frozen()
            d=self.local.frozen.extract(x,y,m,rows,'valid');d.pop('h3')
            d['scored']=m[rows];d['alternate']=alt[rows]
        if cnnpath.exists():
            with np.load(cnnpath) as z:d.update({k:z[k] for k in z.files})
        else:
            if not hasattr(self.local,'cnn'):self.local.cnn=FrozenCNN()
            extra=self.local.cnn.extract(x,d['rows']);d.update(extra)
            # Preserve selection inputs for reproducibility; audit stores moments only.
            if g%4==2:
                cnnpath.parent.mkdir(exist_ok=True);tmp=cnnpath.with_suffix('.tmp.npz')
                np.savez(tmp,**extra);atomic_replace(tmp,cnnpath)
        return d


def stream(groups):
    inputs=Inputs()
    with ThreadPoolExecutor(max_workers=2) as pool:
        def submit(i):
            g=groups[i];cached=(BASE/f'valid_inputs/{g:05d}.npz').exists() and (RUN/f'valid_cnn/{g:05d}.npz').exists()
            return pool.submit(inputs.extract,g,None if cached else inputs.read(g))
        tasks={i:submit(i) for i in range(min(4,len(groups)))}
        for i,g in enumerate(groups):
            d=tasks.pop(i).result()
            if i+4<len(groups):tasks[i+4]=submit(i+4)
            yield g,d


def arrays():
    return heaps([lgb.Booster(model_file=str(ROOT/f'runs/v23_shallow_residual/target{k}.txt')) for k in (0,1)],64)


def predict(net,d,tree_arrays):
    t={k:torch.from_numpy(d[k]) for k in ('h5','cnn_current','cnn_old','n','current','hidden','base9','rows')}
    with torch.no_grad():
        p14,z,q,linear,nn_delta=net.pieces([t]);qq=np.rint(q.numpy()*128).astype(np.int16)
        tree=predict_selected(qq,np.zeros((len(qq),2),np.float32),*tree_arrays,np.array([64,0],np.int64))[:,0]
        p=p14.numpy();lin=linear.numpy();nnn=nn_delta.numpy()
        return np.column_stack((p[:,0]+.25*(lin[:,0]+tree),p[:,1]+.25*nnn[:,1])).astype(np.float32)


def select():
    nets=candidates();assert len(nets)==12,len(nets)
    folder=RUN/'selection_predictions';folder.mkdir(exist_ok=True);manifest=folder/'manifest.json';hashes={}
    for name,net in nets.items():
        h=hashlib.sha256()
        for k,v in net.state_dict().items():h.update(k.encode());h.update(v.numpy().tobytes())
        hashes[name]=h.hexdigest()
    if manifest.exists():assert json.loads(manifest.read_text())['hashes']==hashes
    manifest.write_text(json.dumps(dict(hashes=hashes),indent=2))
    tree=arrays();missing=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    def initialize_worker():torch.set_num_threads(1);torch.set_flush_denormal(True)
    with ThreadPoolExecutor(max_workers=4,initializer=initialize_worker) as pool:
        for i,(g,d) in enumerate(stream(missing)):
            saved={k:d[k] for k in ('teacher','y','scored','alternate')}
            tasks={name:pool.submit(predict,net,d,tree) for name,net in nets.items()}
            for name,task in tasks.items():saved[name]=task.result()
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**saved);atomic_replace(tmp,path)
            if (i+1)%16==0 or i+1==len(missing):event('cnn_adapt_selection_predictions',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    totals=np.zeros((len(nets),2,2,6));refs=np.zeros((2,2,6));names=list(nets)
    for g in range(2,1873,4):
        with np.load(folder/f'{g:05d}.npz') as z:
            for di,key in enumerate(('scored','alternate')):
                keep=z[key];y=z['y'][keep];refs[di]+=moments(y,z['teacher'][keep])
                for ni,name in enumerate(names):totals[ni,di]+=moments(y,z[name][keep])
    s=score(totals);r=score(refs);best=int(np.argmax(s[:,0].mean(1)))
    prior=json.loads((ROOT/'runs/v26_dense_neural/frozen_selection.json').read_text())
    np.testing.assert_allclose(r[0],prior['target_scores'],atol=2e-6,rtol=0)
    choice=names[best];mode,epoch_text,factor_text=choice.split('_')
    config=dict(name=choice,mode=mode,epoch=int(epoch_text[5:]),factor=float(factor_text[6:]),
                selection_score=float(s[best,0].mean()),selection_gain_vs_public26=float(s[best,0].mean()-r[0].mean()),
                target_scores=s[best,0].tolist(),every20_target_scores=s[best,1].tolist(),
                public26_selection_score=float(r[0].mean()),public26_targets=r[0].tolist(),public26_every20=r[1].tolist(),
                candidates=[dict(name=n,score=float(s[i,0].mean()),targets=s[i,0].tolist()) for i,n in enumerate(names)],
                known_public_best=.65548,public_score=None,selection_sequences=468,
                audit_rule='One complete checkpoint and global parameter factor frozen before936odd-sequence audit; positive official mean gain and paired95% interval')
    np.savez(RUN/'selection_moments.npz',moments=totals,reference=refs)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('cnn_adapt_selection_frozen',**{k:v for k,v in config.items() if k!='candidates'})
    return config


def audit(config):
    if config['selection_gain_vs_public26']<=1e-5:
        result=dict(quality_gate_passed=False,reason='No meaningful selection gain over confirmed model26',selection=config)
        (RUN/'final_outcome.json').write_text(json.dumps(result,indent=2));event('cnn_adapt_rejected_on_selection');return
    net=candidates()[config['name']];tree=arrays();folder=RUN/'audit_cache';folder.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint)))
    missing=[g for g in range(1,1873,2) if not (folder/f'{g:05d}.npz').exists()];start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        pred=predict(net,d,tree)
        values=np.asarray([[moments(d['y'][d[key]],p[d[key]]) for p in (pred,d['teacher'])] for key in ('scored','alternate')])
        np.savez(folder/f'{g:05d}.npz',moments=values)
        if (i+1)%32==0 or i+1==len(missing):event('cnn_adapt_frozen_audit',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in range(1,1873,2):
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    values=np.asarray(values);scores=score(values.sum(0));rng=np.random.default_rng(290650);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=scores[:,0].mean(1)-scores[:,1].mean(1)
    old=json.loads((ROOT/'runs/v26_dense_neural/audit_report.json').read_text())
    np.testing.assert_allclose(scores[0,1],[old['official'][k] for k in ('t0','t1')],atol=2e-6,rtol=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    report=dict(official=result(scores[0,0]),public26=result(scores[0,1]),every20=result(scores[1,0]),public26_every20=result(scores[1,1]),
                gain_vs_public26=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),validation_audit_sequences=936,
                quality_gate_passed=bool(gain[0]>0 and ci[0,0]>0),known_public_best=.65548,public_score=None,
                limitation='Historical validation reuse and inherited original-holdout label exposure remain; this adaptation excludes selection/audit labels')
    np.savez(RUN/'audit_moments.npz',validation=values)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('cnn_adapt_audit_complete',**report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    path=RUN/'frozen_selection.json';config=json.loads(path.read_text()) if path.exists() else select()
    if args.audit:audit(config)


if __name__=='__main__':main()
