"""Compare three compact forests, then audit only a frozen passing choice."""
from pathlib import Path
import sys,threading,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission23.helpers.core import *
from submission22.helpers.evaluate import Data as OldData
from submission21.helpers.fast_features import FastEncoder
import submission21.helpers.evaluate as protocol
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import psutil


class Data(OldData):
    def __init__(self):
        super().__init__();self.folder=RUN/'component_cache';self.folder.mkdir(exist_ok=True)
    def valid(self,g,selection=False):
        path=self.folder/f'{g:05d}.npz'
        if path.exists():
            local=self.local
            if not hasattr(local,'cache_reader'):local.cache_reader=Reader('valid');local.cache_encoder=FastEncoder()
            with np.load(path) as z:
                h=z['hidden'];base=z['base'];y=z['y'];rows=z['rows'].astype(np.int64);m=z['scored'];alt=z['alternate']
            x,yy,mm=local.cache_reader.read(g);np.testing.assert_array_equal(yy[rows],y);np.testing.assert_array_equal(mm[rows],m)
            f=local.cache_encoder.extract(x,rows)
            return pack(f,h,base),base,y,(m,alt),rows
        value=super().valid(g,selection);f,base,y,masks,rows=value
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,hidden=f[:,664:920],base=base,y=y,scored=masks[0],alternate=masks[1],rows=rows.astype(np.int16))
        atomic_replace(tmp,path)
        return value


def cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    digest=protocol.fingerprint(states);manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==digest
    manifest.write_text(json.dumps(dict(fingerprint=digest,candidates=list(states)),indent=2))
    groups=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()]
    if not groups:return folder
    data=Data();models={}
    for name,state in states.items():models[name]=make_net('tree').load_state_dict(state).eval()
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks={i:pool.submit(data.valid,g,True) for i,g in enumerate(groups[:12])}
        for i,g in enumerate(groups):
            f,base,y,masks,rows=tasks.pop(i).result()
            if i+12<len(groups):tasks[i+12]=pool.submit(data.valid,groups[i+12],True)
            d=dict(base=base,y=y,scored=masks[0],alternate=masks[1],rows=rows.astype(np.int16))
            with torch.no_grad():
                xx=torch.from_numpy(f)
                for name,model in models.items():d[name]=base+model(xx).numpy()
            p=folder/f'{g:05d}.npz';tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**d);atomic_replace(tmp,p)
            if (i+1)%32==0 or i+1==len(groups):event('tree_residual_selection_predictions',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();allowed=p.cpu_affinity();requested=(0,2,4,6,8,10,12,14)
    if all(v in allowed for v in requested):p.cpu_affinity(list(requested))
    shutil.copy2(OLD/'cache_complete.json',RUN/'cache_complete.json')
    FastEncoder().extract(np.zeros((1,112),np.float32),np.asarray([0],np.int64))
    protocol.RUN=RUN;protocol.event=event;protocol.make_net=make_net;protocol.BLENDS=(0.,.125,.25,.5,1.)
    protocol.selection_cache=cache
    states=candidates();assert len(states)==3
    path=RUN/'frozen_selection.json'
    if path.exists():config=json.loads(path.read_text())
    else:
        config=protocol.select(states);config['residual_mode']=True
        config['selection_rule']='Fixed linear plus one16/32/64tree pair, blends0/.125/.25/.5/1; every20floor; minimum official gain.0003'
        path.write_text(json.dumps(config,indent=2))
    data=Data();protocol.audit(states,config,prepare_override=data.audit,workers=6)


if __name__=='__main__':main()
