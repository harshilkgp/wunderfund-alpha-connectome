"""Cache full upstream states; supervision uses fit groups only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission28.helpers.core import *
from submission12.helpers.core import Extractor
from submission21.helpers.fast_features import FastEncoder
from submission25.helpers.numeric import heaps,predict_selected
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import threading,psutil,argparse,lightgbm as lgb


def plan():
    path=RUN/'cache_plan.json'
    if path.exists():return json.loads(path.read_text())
    fit,holdout=splits()
    original=np.random.default_rng(280624).choice(fit,1024,replace=False)
    records=[dict(source='train',group=int(g),count=256) for g in sorted(original)]
    records += [dict(source='valid',group=g,count=0) for g in range(0,1873,4)]
    value=dict(records=records,original_sequences=1024,valid_fit_sequences=469,seed=280624,
               original_source_weight=.25,valid_sampling='Every second scored row, after warm-up',
               original_sampling='256uniform rows after warm-up',upstream='Frozen first3SSM blocks; full2500slow positions',
               feature_dtype='float32',selection_groups_excluded=True,audit_groups_excluded=True,
               parent_public_score=.65548)
    path.write_text(json.dumps(value,indent=2));return value


class Frozen:
    def __init__(self):
        self.net=spectral();self.norm=normalizer();self.extractor=Extractor();self.head=old_head();self.neural=head26()
        self.mean,self.std,self.coef=fixed()
        self.tree=lgb.Booster(model_file=str(ROOT/'runs/v23_shallow_residual/target0.txt'))
        self.propensity=lgb.Booster(model_file=str(ROOT/'runs/v21_quadratic/propensity_model.txt'))
        self.rate=json.loads((ROOT/'runs/v21_quadratic/propensity_report.json').read_text())['rule']
        # The fitted classifier's rate is reconstructed from its fit-only data.
        p=json.loads((ROOT/'runs/v21_quadratic/cache_plan.json').read_text())
        indices=[]
        for r in p['records']:
            if r['source']=='valid' and r['group']%20!=0:indices.extend(range(r['offset'],r['offset']+r['count'],4))
        mask=np.load(ROOT/'runs/v21_quadratic/train_cache/scored.npy',mmap_mode='r')
        self.rate=float(np.asarray(mask[indices]).mean());mask._mmap.close()
    def extract(self,x,y,mask,rows,source):
        current_full=features(x,self.norm)
        with torch.no_grad():
            h=torch.relu(self.net.embed(torch.from_numpy(current_full[None,::8])))
            for block in self.net.blocks[:-1]:h,_=block(h,need_final=False)
            h3=h.numpy()[0].copy();last,_=self.net.blocks[-1](h,need_final=False)
            n=self.net.norm(last).numpy()[0,rows//8].copy()
        latent,base9=self.extractor.extract(x,rows)
        current=current_full[rows].copy();f=np.column_stack((n,current)).astype(np.float32)
        with torch.no_grad():
            raw=self.head(torch.from_numpy(f),torch.from_numpy(base9)).numpy()
        p14=(base9+np.array([.25,.125],np.float32)*(raw-base9))*np.array([1.5,1.25],np.float32)
        packed=pack(f,latent[:,:256],p14);z=np.clip((packed-self.mean)/self.std,-8,8)
        q=(np.rint(z*128)/128).astype(np.float32)
        tree0=self.tree.predict(q,num_iteration=64,num_threads=1).astype(np.float32)
        linear=(z@self.coef[:,:922].T+self.coef[:,922]).astype(np.float32)
        with torch.no_grad():nn_delta=self.neural(torch.from_numpy(q)).numpy()
        teacher=np.column_stack((p14[:,0]+.25*(linear[:,0]+tree0),p14[:,1]+.25*nn_delta[:,1])).astype(np.float32)
        if source=='valid':weight=np.ones(len(rows),np.float32)
        else:weight=(.25*np.clip(self.propensity.predict(f,num_threads=1)/self.rate,.25,4)).astype(np.float32)
        return dict(h3=h3,n=n,current=current,hidden=latent[:,:256].copy(),base9=base9,
                    teacher=teacher,tree0=tree0,y=y[rows],source=weight,rows=rows.astype(np.int64))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--max-new',type=int,default=0);args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    spec=plan();records=[r for r in spec['records'] if not (CACHE/f"{r['source']}_{r['group']:05d}.npz").exists()]
    if args.max_new:records=records[:args.max_new]
    readers={};local=threading.local();start=time.perf_counter()
    def work(r,x,y,m):
        torch.set_flush_denormal(True)
        if not hasattr(local,'frozen'):local.frozen=Frozen()
        if r['source']=='valid':rows=np.flatnonzero(m&(np.arange(20000)>=99))[::2]
        else:rows=np.sort(np.random.default_rng(spec['seed']+r['group']).choice(np.arange(99,20000),r['count'],replace=False))
        return local.frozen.extract(x,y,m,rows,r['source'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        def submit(i):
            r=records[i]
            if r['source'] not in readers:readers[r['source']]=Reader(r['source'])
            x,y,m=readers[r['source']].read(r['group'])
            return pool.submit(work,r,x,y,m)
        todo={i:submit(i) for i in range(min(6,len(records)))}
        for i,r in enumerate(records):
            value=todo.pop(i).result()
            if i+6<len(records):todo[i+6]=submit(i+6)
            path=CACHE/f"{r['source']}_{r['group']:05d}.npz";tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,**value);atomic_replace(tmp,path)
            if (i+1)%16==0 or i+1==len(records):event('memory_adapt_fit_cache',groups=i+1,total=len(records),seconds=round(time.perf_counter()-start,1))
    complete=all((CACHE/f"{r['source']}_{r['group']:05d}.npz").exists() for r in spec['records'])
    if complete:(RUN/'cache_complete.json').write_text(json.dumps(dict(sequences=len(spec['records']),complete=True),indent=2))
    event('memory_adapt_cache_finished',complete=complete,new_sequences=len(records))


if __name__=='__main__':main()
