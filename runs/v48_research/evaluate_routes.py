"""Compare training routes on selection sequences, never on the audit."""
from common import *
import argparse
import lightgbm as lgb
from concurrent.futures import ThreadPoolExecutor
from runs.v43_47_batch.common import hidden_quantize


def read(g):
    with np.load(FEATURES/f'{g:05d}.npz') as z:
        return {k:z[k] for k in z.files}


def stream(groups):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={i:pool.submit(read,g) for i,g in enumerate(groups[:4])}
        for i,g in enumerate(groups):
            d=futures.pop(i).result()
            if i+4<len(groups):futures[i+4]=pool.submit(read,groups[i+4])
            yield g,d


class Models:
    def __init__(self, kinds=('direct','teacher')):
        self.root=RootForecast()
        self.nets={}
        self.options=[dict(kind='reference',name='reference42')]
        for kind in kinds:
            for epoch in (2,6,12) if kind!='distilled' else (2,4,8):
                path=RUN/f'{kind}_epoch{epoch}.pt'
                if kind=='teacher':
                    net=Teacher();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['ema']);net.eval()
                    key=f'{kind}_epoch{epoch}';self.nets[key]=net
                    for blend in (.25,.5,1.):self.options.append(dict(kind=kind,key=key,blend=blend,name=f'{key}_blend{blend:g}'))
                else:
                    for factor in (.25,.5,1.):
                        key=f'{kind}_epoch{epoch}_factor{factor:g}'
                        self.nets[key]=load_student(path,factor)
                        for forest in (False,True):
                            self.options.append(dict(kind=kind,key=key,epoch=epoch,factor=factor,forest=forest,
                                name=f'{key}_forest{int(forest)}'))

    def predict(self,d):
        ref,_,_=self.root.predict(d)
        _,_,_,base=self.root.neural.pieces(d)
        d['fixed']=base
        pieces={}
        for key,net in self.nets.items():
            if key.startswith('teacher'):
                with torch.no_grad():delta=net(torch.from_numpy(d['q'].astype(np.float32)/128)).numpy()
                pieces[key]=(delta,None)
            else:
                p,h=student_prediction(net,d)
                f=hidden_quantize(h).astype(np.float32)/1024
                tree=np.column_stack([m.predict(f,num_iteration=32,num_threads=1) for m in self.root.models]).astype(np.float32)
                pieces[key]=(p,.125*tree)
        predictions=[]
        for o in self.options:
            if o['kind']=='reference':predictions.append(ref)
            elif o['kind']=='teacher':predictions.append((ref+np.float32(o['blend'])*pieces[o['key']][0]).astype(np.float32))
            else:
                p,delta=pieces[o['key']]
                predictions.append((p+delta if o['forest'] else p).astype(np.float32))
        return predictions


def select(kinds,phase):
    if (RUN/f'{phase}_selection.json').exists():
        return json.loads((RUN/f'{phase}_selection.json').read_text())
    model=Models(kinds)
    folder=RUN/f'{phase}_selection_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256(json.dumps(model.options,sort_keys=True).encode())
    for key,net in sorted(model.nets.items()):
        digest.update(key.encode())
        for name,value in net.state_dict().items():
            digest.update(name.encode());digest.update(value.detach().numpy().tobytes())
    manifest=dict(fingerprint=digest.hexdigest(),options=model.options)
    if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_text())==manifest
    else:write(folder/'manifest.json',manifest)
    groups=list(range(2,1873,4));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    start=time.perf_counter()
    for i,(g,d) in enumerate(stream(missing)):
        p=np.array(model.predict(d))
        mm=np.array([all_moments(d['y'][d[mask]],p[:,d[mask]]) for mask in ('scored','alternate')])
        np.savez(folder/f'{g:05d}.npz',moments=mm)
        if (i+1)%32==0 or i+1==len(missing):
            event('selection_comparison',phase_name=phase,groups=len(groups)-len(missing)+i+1,total=468,seconds=round(time.perf_counter()-start,1))
    values=[]
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as z:values.append(z['moments'])
    ss=score(np.array(values).sum(0))
    table=[]
    for j,o in enumerate(model.options):
        table.append(dict(option=o,official=result(ss[0,j]),every20=result(ss[1,j]),
            gain=float(ss[0,j].mean()-ss[0,0].mean()),every20_gain=float(ss[1,j].mean()-ss[1,0].mean())))
    choices={}
    for kind in kinds:
        eligible=[r for r in table if r['option']['kind']==kind and r['gain']>0 and r['every20_gain']>=-.0002]
        if eligible:
            best=max(eligible,key=lambda r:r['gain'])
            # Favor smaller updates within the prespecified near-tie range.
            near=[r for r in eligible if r['gain']>=best['gain']-.00002]
            best=min(near,key=lambda r:r['option'].get('blend',r['option'].get('factor',1.)))
            choices[kind]=best
            event('training_route_selected',kind=kind,**best)
        else:
            choices[kind]=None
            event('training_route_rejected',kind=kind,best=max([r for r in table if r['option']['kind']==kind],key=lambda r:r['gain']))
    report=dict(options=table,choices=choices,reference=table[0],sequences=468,audit_seen=False)
    write(RUN/f'{phase}_selection.json',report)
    np.savez(RUN/f'{phase}_selection_moments.npz',moments=np.array(values))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('initial','distilled'),default='initial');args=p.parse_args()
    setup(4)
    select(('direct','teacher') if args.phase=='initial' else ('distilled',),args.phase)
