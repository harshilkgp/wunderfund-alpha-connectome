"""Fit shallow conditional corrections on the expanded fitting population."""
from common import *
from evaluate_routes import stream
from runs.v43_47_batch.common import hidden_quantize
import lightgbm as lgb
import argparse
INNOVATION_CACHE=RUN/'innovation_fit.npy'


def select_base():
    path=RUN/'base_selection.json'
    if path.exists():return json.loads(path.read_text())
    choices=[]
    for phase in ('initial','distilled'):
        p=RUN/f'{phase}_selection.json'
        if p.exists():
            for kind,value in json.loads(p.read_text())['choices'].items():
                if kind!='teacher' and value is not None:choices.append(value)
    if choices:
        best=max(choices,key=lambda r:r['gain'])
        near=[r for r in choices if r['gain']>=best['gain']-.00002]
        best=min(near,key=lambda r:r['option']['factor'])
    else:
        best=dict(option=dict(kind='reference',name='reference42'),gain=0.,every20_gain=0.)
    write(path,best);event('deployment_head_frozen',**best)
    return best


class Base:
    def __init__(self,selected=None):
        self.selected=selected or select_base()
        self.option=self.selected['option']
        self.root=RootForecast()
        self.net=self.root.neural.net if self.option['kind']=='reference' else load_student(
            RUN/f"{self.option['kind']}_epoch{self.option['epoch']}.pt",self.option['factor'])
        self.root_forest=self.option['kind']=='reference' or self.option['forest']

    def predict(self,d):
        if 'fixed' not in d:
            _,_,_,base=self.root.neural.pieces(d)
            d['fixed']=base
        p,h=student_prediction(self.net,d)
        hq=hidden_quantize(h)
        if self.root_forest:
            delta=np.column_stack([m.predict(hq.astype(np.float32)/1024,num_iteration=32,num_threads=1)
                for m in self.root.models]).astype(np.float32)
            p=(p+np.float32(.125)*delta).astype(np.float32)
        extra=np.column_stack((np.clip(p,-8,8),np.clip(abs(p),0,8)))
        f=np.column_stack((hq,np.rint(extra*np.float32(1024)).astype(np.int16))).astype(np.int16)
        return p,h,f


def prepare(base):
    path=RUN/'forest_fit_complete.json'
    if path.exists():return
    dd=data();n=len(dd['q']);pred=np.empty((n,2),np.float32)
    f=np.lib.format.open_memmap(RUN/'forest_fit_features.npy',mode='w+',dtype=np.int16,shape=(n,132))
    start=time.perf_counter()
    for a in range(0,n,8192):
        b=min(a+8192,n)
        pp,_,ff=base.predict({k:np.array(dd[k][a:b]) for k in ('q','fixed')})
        pred[a:b]=pp;f[a:b]=ff
        if (a//8192+1)%32==0 or b==n:
            f.flush();event('forest_fitting_features',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
    f.flush();f._mmap.close();np.save(RUN/'forest_fit_base.npy',pred)
    residual,weights,obj=objective(np.array(dd['y']),pred,np.array(dd['source']))
    np.save(RUN/'forest_fit_target.npy',residual);np.save(RUN/'forest_fit_weight.npy',weights)
    write(path,dict(rows=n,features=132,base=base.selected,objective=obj,fitting_labels_only=True))
    close(dd)


class Features(lgb.Sequence):
    batch_size=2048
    def __init__(self,family):
        self.family=family;self.calls=0;self.open()
    def open(self):
        self.f=np.load(RUN/'forest_fit_features.npy',mmap_mode='r')
        self.innov=np.load(INNOVATION_CACHE,mmap_mode='r') if self.family=='innovation' else None
    def __len__(self):return len(self.f)
    def __getitem__(self,key):
        f=np.array(self.f[key],np.float32)
        if self.innov is not None:
            v=np.array(self.innov[key],np.float32)
            f=np.concatenate((f,v,abs(v)),axis=-1)
        f/=np.float32(1024)
        self.calls+=1
        if self.calls%128==0:
            self.f._mmap.close()
            if self.innov is not None:self.innov._mmap.close()
            self.open()
        return f.astype(np.float64) if f.ndim==1 else f


def train(family):
    if (RUN/f'forest_{family}_complete.json').exists():return
    f=Features(family)
    target=np.load(RUN/'forest_fit_target.npy');w=np.load(RUN/'forest_fit_weight.npy')
    params=dict(objective='regression',metric='None',learning_rate=.04,max_depth=3,num_leaves=8,
        min_data_in_leaf=5000,lambda_l2=200.,path_smooth=200.,feature_fraction=.8,bagging_fraction=.85,
        bagging_freq=1,max_bin=31,bin_construct_sample_cnt=100000,num_threads=4,deterministic=True,
        force_col_wise=True,boost_from_average=False,verbosity=-1,seed=481028)
    start=time.perf_counter()
    for k in (0,1):
        path=RUN/f'forest_{family}_target{k}.txt'
        if not path.exists():
            ds=lgb.Dataset(f,label=np.ascontiguousarray(target[:,k]),weight=np.ascontiguousarray(w[:,k]),params=params)
            model=lgb.train(params,ds,num_boost_round=64);model.save_model(str(path))
            del ds,model
        event('conditional_forest_trained',family=family,target=k,trees=64,seconds=round(time.perf_counter()-start,1))
    write(RUN/f'forest_{family}_complete.json',dict(params=params,trees=64,rows=len(f),features=356 if family=='innovation' else 132))
    f.f._mmap.close()
    if f.innov is not None:f.innov._mmap.close()


def select(base):
    path=RUN/'frozen_selection.json'
    if path.exists():return json.loads(path.read_text())
    models={(basis,family):[lgb.Booster(model_file=str((RUN/'root_control' if basis=='root' else RUN)/f'forest_{family}_target{k}.txt'))
        for k in (0,1)] for basis in ('root','adapted') for family in ('hidden','innovation')}
    rootbase=Base(dict(option=dict(kind='reference',name='reference42'),gain=0.,every20_gain=0.))
    bases={'root':rootbase,'adapted':base}
    options=[]
    for basis in bases:
        options.append(dict(basis=basis,family='none',trees=0,blend=0.,name=basis+'_base'))
        options.extend(dict(basis=basis,family=family,trees=count,blend=blend,
            name=f'{basis}_{family}_trees{count}_blend{blend:g}')
            for family in ('hidden','innovation') for count in (16,32,64) for blend in (.0625,.125,.25,.5))
    folder=RUN/'final_selection_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256(json.dumps(dict(options=options,base=base.selected),sort_keys=True).encode())
    for basis,family in models:
        model_dir=RUN/'root_control' if basis=='root' else RUN
        for k in (0,1):digest.update((model_dir/f'forest_{family}_target{k}.txt').read_bytes())
    manifest=dict(fingerprint=digest.hexdigest(),options=options)
    if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_text())==manifest
    else:write(folder/'manifest.json',manifest)
    groups=list(range(2,1873,4));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        pieces={basis:net.predict(d) for basis,net in bases.items()}
        ref=pieces['root'][0]
        with np.load(RUN/f'innovation_valid/{g:05d}.npz') as z:innov=z['q']
        features={}
        for basis in bases:
            f=pieces[basis][2]
            features[(basis,'hidden')]=f.astype(np.float32)/1024
            features[(basis,'innovation')]=np.column_stack((f,innov,abs(innov))).astype(np.float32)/1024
        delta={(basis,family,count):np.column_stack([m.predict(features[(basis,family)],num_iteration=count,num_threads=1)
            for m in models[(basis,family)]]).astype(np.float32) for basis,family in models for count in (16,32,64)}
        predictions=[]
        for o in options:
            p=pieces[o['basis']][0]
            if o['trees']:p=(p+np.float32(o['blend'])*delta[(o['basis'],o['family'],o['trees'])]).astype(np.float32)
            predictions.append(p)
        predictions.append(ref)
        pp=np.array(predictions)
        mm=np.array([all_moments(d['y'][d[mask]],pp[:,d[mask]]) for mask in ('scored','alternate')])
        np.savez(folder/f'{g:05d}.npz',moments=mm)
        if (i+1)%64==0 or i+1==len(missing):event('final_correction_selection',groups=len(groups)-len(missing)+i+1,total=468,seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    ss=score(np.array(values).sum(0));table=[]
    for j,o in enumerate(options):
        table.append(dict(option=o,official=result(ss[0,j]),every20=result(ss[1,j]),
            gain=float(ss[0,j].mean()-ss[0,-1].mean()),every20_gain=float(ss[1,j].mean()-ss[1,-1].mean())))
    eligible=[r for r in table if r['gain']>0 and r['every20_gain']>=-.0002]
    if eligible:
        best=max(eligible,key=lambda r:r['gain'])
        near=[r for r in eligible if r['gain']>=best['gain']-.00002]
        best=min(near,key=lambda r:(r['option']['trees'],r['option']['blend']))
        selected=dict(base=bases[best['option']['basis']].selected,correction=best,reference=result(ss[0,-1]),reference_every20=result(ss[1,-1]),
            sequence_count=468,audit_seen=False,public_score=None)
    else:
        selected=dict(base=dict(option=dict(kind='reference',name='reference42')),
            correction=dict(option=dict(family='none',trees=0,blend=0.),official=result(ss[0,-1]),every20=result(ss[1,-1]),gain=0.,every20_gain=0.),
            use_confirmed_reference=True,sequence_count=468,audit_seen=False,public_score=None)
    paths=[ROOT/'submission42.zip',ROOT/'submission37/neural_weights.npz',
        ROOT/'runs/v38_42_batch/42_target0.txt',ROOT/'runs/v38_42_batch/42_target1.txt']
    chosen_base=selected['base']['option']
    if chosen_base['kind']!='reference':
        paths.append(RUN/f"{chosen_base['kind']}_epoch{chosen_base['epoch']}.pt")
    chosen_correction=selected['correction']['option']
    if chosen_correction['trees']:
        model_dir=RUN/'root_control' if chosen_correction.get('basis')=='root' else RUN
        paths.extend(model_dir/f"forest_{chosen_correction['family']}_target{k}.txt" for k in (0,1))
    selected['model_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write(RUN/'final_selection_report.json',dict(options=table,selected=selected))
    np.savez(RUN/'final_selection_moments.npz',moments=np.array(values))
    write(path,selected);event('single_final_candidate_frozen',**selected)
    return selected


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('train','select','all'),default='all');args=p.parse_args()
    setup(4);base=Base()
    if args.stage in ('train','all'):
        prepare(base)
        for family in ('hidden','innovation'):train(family)
    if args.stage in ('select','all'):select(base)
