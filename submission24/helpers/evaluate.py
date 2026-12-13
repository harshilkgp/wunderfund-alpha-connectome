"""Compare rational corrections using the shared, frozen component cache."""
from pathlib import Path
import sys,psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission24.helpers.core import *
from submission23.helpers.evaluate import Data
import submission21.helpers.evaluate as protocol
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits


def cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    digest=protocol.fingerprint(states);manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==digest
    manifest.write_text(json.dumps(dict(fingerprint=digest,candidates=list(states)),indent=2))
    groups=[g for g in range(2,1873,4) if not (folder/f'{g:05d}.npz').exists()]
    if not groups:return folder
    data=Data();models={name:make_net('moment').load_state_dict(s).eval() for name,s in states.items()};start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        todo={i:pool.submit(data.valid,g,True) for i,g in enumerate(groups[:8])}
        for i,g in enumerate(groups):
            f,base,y,masks,rows=todo.pop(i).result()
            if i+8<len(groups):todo[i+8]=pool.submit(data.valid,groups[i+8],True)
            d=dict(base=base,y=y,scored=masks[0],alternate=masks[1],rows=rows.astype(np.int16))
            with torch.no_grad():
                xx=torch.from_numpy(f)
                for name,model in models.items():d[name]=base+model(xx).numpy()
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**d);atomic_replace(tmp,path)
            if (i+1)%64==0 or i+1==len(groups):event('moment_ratio_selection_predictions',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (0,2,4,6,8,10,12,14) if v in allowed]
    if len(cores)==8:p.cpu_affinity(cores)
    protocol.RUN=RUN;protocol.event=event;protocol.make_net=make_net;protocol.BLENDS=(0.,.125,.25,.5,1.);protocol.selection_cache=cache
    states=candidates();path=RUN/'frozen_selection.json'
    if path.exists():config=json.loads(path.read_text())
    else:
        config=protocol.select(states);config['residual_mode']=True
        config['selection_rule']='One analytic moment ratio, fixed denominator floor.15, blends0/.125/.25/.5/1, every20floor; no extra calibration'
        path.write_text(json.dumps(config,indent=2))
    data=Data();protocol.audit(states,config,prepare_override=data.audit,workers=4)


if __name__=='__main__':main()
