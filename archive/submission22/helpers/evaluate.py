"""Select a residual, then reuse the fixed audit/bootstrapping protocol."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from submission21.helpers.fast_features import FastEncoder
import submission21.helpers.evaluate as protocol
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import threading,psutil


class Data:
    def __init__(self):
        self.local=threading.local();self.head=old_head()
        self.q=np.load(DATA/'train_cache/x.npy',mmap_mode='r')
        self.h=np.load(RUN/'train_cache/hidden.npy',mmap_mode='r')
        self.base=np.load(RUN/'train_cache/base.npy',mmap_mode='r')
        self.y=np.load(DATA/'train_cache/y.npy',mmap_mode='r')
    def valid(self,g,selection=False):
        torch.set_flush_denormal(True);local=self.local
        if not hasattr(local,'reader'):local.reader=Reader('valid');local.features=FastEncoder();local.extractor=Extractor()
        x,y,m=local.reader.read(g);alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
        f=local.features.extract(x,rows);latent,base9=local.extractor.extract(x,rows)
        if selection:
            with np.load(ROOT/f'runs/v14_fast_head/selection_cache/{g:05d}.npz') as z:
                np.testing.assert_array_equal(z['rows'],rows)
                base=apply14(z[C14['name']],z['base'],C14)
        else:
            with torch.no_grad():base=apply14(self.head(torch.from_numpy(f),torch.from_numpy(base9)).numpy(),base9,C14)
        return pack(f,latent,base),base,y[rows],(m[rows],alt[rows]),rows
    def audit(self,item):
        if item['source']=='valid':return self.valid(item['group'])[:4]
        a=item['offset'];b=a+item['count'];base=np.array(self.base[a:b],copy=True)
        f=pack(np.array(self.q[a:b],np.float32),np.array(self.h[a:b],np.float32),base)
        return f,base,np.array(self.y[a:b],copy=True),(np.ones(b-a,bool),np.ones(b-a,bool))


def cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    digest=protocol.fingerprint(states);manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==digest
    manifest.write_text(json.dumps(dict(fingerprint=digest,candidates=list(states)),indent=2))
    groups=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()]
    if not groups:return folder
    data=Data();models={}
    for name,state in states.items():m=make_net(name.split('_')[0]);m.load_state_dict(state);m.eval();models[name]=m
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={i:pool.submit(data.valid,g,True) for i,g in enumerate(groups[:12])}
        for i,g in enumerate(groups):
            f,base,y,masks,rows=futures.pop(i).result()
            if i+12<len(groups):futures[i+12]=pool.submit(data.valid,groups[i+12],True)
            d=dict(base=base,y=y,scored=masks[0],alternate=masks[1],rows=rows.astype(np.int16))
            with torch.no_grad():
                xx=torch.from_numpy(f)
                for name,model in models.items():d[name]=base+model(xx).numpy()
            p=folder/f'{g:05d}.npz';tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**d);os.replace(tmp,p)
            if (i+1)%32==0 or i+1==len(groups):event('state_residual_selection_predictions',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();allowed=p.cpu_affinity();requested=(0,2,4,6,8,10,12,14)
    cores=[v for v in requested if v in allowed]
    if len(cores)==len(requested):p.cpu_affinity(cores)
    FastEncoder().extract(np.zeros((1,112),np.float32),np.asarray([0],np.int64))
    protocol.RUN=RUN;protocol.event=event;protocol.make_net=make_net
    protocol.BLENDS=(0.,.125,.25,.5,1.)
    protocol.selection_cache=cache
    states=candidates();assert len(states)==12,len(states)
    path=RUN/'frozen_selection.json'
    if path.exists():config=json.loads(path.read_text())
    else:
        config=protocol.select(states);config['residual_mode']=True
        config['selection_rule']='One complete residual state; blends0/.125/.25/.5/1; every20mean>=14; no new calibration'
        path.write_text(json.dumps(config,indent=2))
    if config['improved_on_selection']:
        event('state_residual_waiting_for_original_holdout')
        while not (RUN/'cache_complete.json').exists():
            marker=json.loads((RUN/'fit_cache_complete.json').read_text())
            if not psutil.pid_exists(marker['producer_pid']):raise RuntimeError('Holdout producer stopped before completion')
            time.sleep(5)
    data=Data();protocol.audit(states,config,prepare_override=data.audit,workers=6)
    report=RUN/'audit_report.json'
    if report.exists():
        d=json.loads(report.read_text())
        d['validation_feature_precision']='Full float32 causal features and GRU states'
        d['original_holdout_feature_precision']='Float16 cached causal features/GRU states, float32 frozen-parent forecasts'
        report.write_text(json.dumps(d,indent=2))


if __name__=='__main__':main()
