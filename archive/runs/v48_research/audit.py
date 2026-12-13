"""One frozen candidate; honest global metrics and paired sequence uncertainty."""
from common import *
from forest import Base
from evaluate_routes import stream
from innovation_data import Reader as InnovationReader, selected as innovation_selected, changes
from submission25.helpers.core import packed_cache
import lightgbm as lgb
import argparse


class Frozen:
    def __init__(self):
        self.config=json.loads((RUN/'frozen_selection.json').read_text())
        for path,digest in self.config['model_hashes'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,(path,'Frozen model changed')
        self.base=Base(self.config['base'])
        self.option=self.config['correction']['option']
        model_dir=RUN/'root_control' if self.option.get('basis')=='root' else RUN
        self.models=[lgb.Booster(model_file=str(model_dir/f"forest_{self.option['family']}_target{k}.txt"))
            for k in (0,1)] if self.option['trees'] else None
        self.innovation=self.option['family']=='innovation' and self.option['trees']>0

    def predict(self,d,innovation=None):
        p,_,f=self.base.predict(d)
        reference,_,_=self.base.root.predict(d)
        if self.models:
            if self.innovation:
                assert innovation is not None
                f=np.column_stack((f,innovation,abs(innovation)))
            delta=np.column_stack([m.predict(f.astype(np.float32)/1024,num_iteration=self.option['trees'],num_threads=1)
                for m in self.models]).astype(np.float32)
            p=(p+np.float32(self.option['blend'])*delta).astype(np.float32)
        return p,reference


def intervals(values,seed=481028):
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(2000):
        ss=score(values[rng.integers(0,len(values),len(values))].sum(0))
        draws.append(ss[...,0,:].mean(-1)-ss[...,1,:].mean(-1))
    return np.quantile(draws,[.025,.975],axis=0)


def audit(model):
    path=RUN/'audit_report.json'
    if path.exists():return json.loads(path.read_text())
    reader=InnovationReader('valid') if model.innovation else None
    folder=RUN/'audit_cache';folder.mkdir(exist_ok=True)
    signature=hashlib.sha256((RUN/'frozen_selection.json').read_bytes()).hexdigest()
    if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_text())['selection_sha256']==signature
    else:write(folder/'manifest.json',dict(selection_sha256=signature,read_only_frozen_model=True))
    groups=list(range(1,1873,2));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        innov=innovation_selected(g,reader) if model.innovation else None
        p,ref=model.predict(d,innov)
        values=np.array([[moments(d['y'][d[mask]],pred[d[mask]]) for pred in (p,ref)]
            for mask in ('scored','alternate')])
        np.savez(folder/f'{g:05d}.npz',moments=values)
        if (i+1)%64==0 or i+1==len(missing):event('single_candidate_audit',groups=i+1,total=len(missing),seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    values=np.array(values);ss=score(values.sum(0))
    np.testing.assert_allclose(ss[0,1],[.6773635265596406,.6858206732085108],atol=2e-7,rtol=0)
    ci=intervals(values)
    gain=ss[:,0].mean(-1)-ss[:,1].mean(-1)
    report=dict(official=result(ss[0,0]),reference42=result(ss[0,1]),every20=result(ss[1,0]),reference42_every20=result(ss[1,1]),
        gain_vs42=float(gain[0]),every20_gain_vs42=float(gain[1]),paired_interval95_vs42=ci[:,0].tolist(),
        paired_every20_interval95_vs42=ci[:,1].tolist(),sequences=len(values),bootstrap_samples=2000,
        quality_gate_passed=bool(gain[0]>0 and ci[0,0]>0 and gain[1]>=-.0002),
        frozen_selection_sha256=signature,public_score=None,
        limitation='Historical validation reuse and inherited original holdout label exposure; interval is descriptive and is not a guarantee of public or private gains; no audit retuning')
    np.savez(RUN/'audit_moments.npz',moments=values);write(path,report)
    event('frozen_audit_complete',**report)
    return report


def holdout(model):
    path=RUN/'original_holdout_report.json'
    if path.exists():return
    reader=InnovationReader('train') if model.innovation else None
    plan=json.loads((ROOT/'runs/v21_quadratic/cache_plan.json').read_text())
    records=[r for r in plan['records'] if r['role']=='holdout']
    yy=np.load(ROOT/'runs/v21_quadratic/train_cache/y.npy',mmap_mode='r')
    mean,std,coef=fixed();folder=RUN/'original_holdout_cache';folder.mkdir(exist_ok=True)
    start=time.perf_counter();values=[]
    for i,r in enumerate(records):
        dest=folder/f"{r['group']:05d}.npz"
        if not dest.exists():
            ix=np.arange(r['offset'],r['offset']+r['count'])
            f=packed_cache(ix);z=np.clip((f-mean)/std,-8,8)
            d=dict(q=np.rint(z*128).astype(np.int16),base=f[:,-2:],linear=(z@coef[:,:922].T+coef[:,922]).astype(np.float32))
            innov=None
            if model.innovation:
                x,y,_=reader.read(r['group'])
                rows=np.sort(np.random.default_rng(plan['seed']+r['group']).choice(np.arange(99,20000),r['count'],replace=False))
                np.testing.assert_array_equal(y[rows],yy[ix]);innov=changes(x,rows,reader.std)
            p,ref=model.predict(d,innov)
            np.savez(dest,moments=np.array([moments(yy[ix],pred) for pred in (p,ref)]))
        with np.load(dest) as z:values.append(z['moments'])
        if (i+1)%128==0 or i+1==len(records):event('unmasked_original_holdout',groups=i+1,total=len(records),seconds=round(time.perf_counter()-start,1))
    values=np.array(values);ss=score(values.sum(0));ci=intervals(values,481029)
    report=dict(candidate=result(ss[0]),reference42=result(ss[1]),gain_vs42=float(ss[0].mean()-ss[1].mean()),
        paired_interval95_vs42=ci.tolist(),sequences=len(records),rows=sum(r['count'] for r in records),
        inherited_backbone_label_exposure=True,new_component_fitting_labels=False,used_for_retuning=False)
    np.savez(RUN/'original_holdout_moments.npz',moments=values);write(path,report)
    yy._mmap.close();event('original_holdout_complete',**report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('audit','holdout','all'),default='all');args=p.parse_args()
    setup(4);model=Frozen()
    if args.stage in ('audit','all'):audit(model)
    if args.stage in ('holdout','all'):holdout(model)
