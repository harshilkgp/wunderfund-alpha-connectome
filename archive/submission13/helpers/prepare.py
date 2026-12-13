"""Reuse frozen latent train cache and append exactly streamed order-flow."""
from common import *
import argparse
from threadpoolctl import threadpool_limits


def training():
    from submission8.helpers.data import Reader
    p=plan();items=p['records'];path=RUN/'train_orderflow.npy';progress=RUN/'train_progress.json'
    done=0
    if progress.exists():
        d=json.loads(progress.read_text());assert d['fingerprint']==fingerprint();done=d['groups']
    if done==len(items):return
    if not path.exists():
        a=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(p['rows'],324));a.flush();a._mmap.close()
    a=np.lib.format.open_memmap(path,mode='r+');target=np.load(OLD/'train_cache/y.npy',mmap_mode='r');readers={};start=time.perf_counter()
    for i in range(done,len(items)):
        item=items[i];source=item['source'];group=item['group']
        if source=='valid':assert group%4==0
        if source not in readers:readers[source]=Reader(source)
        x,y,_=readers[source].read(group);seed=120203+group+(1_000_000 if source=='valid' else 0)
        rows=np.sort(np.random.default_rng(seed).choice(np.arange(99,20000),item['count'],replace=False))
        startrow=item['offset'];endrow=startrow+item['count'];np.testing.assert_array_equal(y[rows],target[startrow:endrow])
        a[startrow:endrow]=orderflow_features(x,rows)
        if (i+1)%32==0 or i+1==len(items):
            a.flush();a._mmap.close();a=np.lib.format.open_memmap(path,mode='r+')
            progress.write_text(json.dumps(dict(groups=i+1,rows=endrow,fingerprint=fingerprint()),indent=2))
            event('train','orderflow_training_cache',groups=i+1,total=len(items),seconds=round(time.perf_counter()-start,1))
    a.flush();a._mmap.close()


def selection():
    import torch
    from submission12.helpers.core import Extractor,Reader
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    folder=RUN/'selection_features';folder.mkdir(exist_ok=True);manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint()
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint(),features=DIM,groups_rule='valid%4==2',labels_used_for_training=False),indent=2))
    groups=list(range(2,1873,4));engine=Extractor();reader=Reader('valid');start=time.perf_counter()
    for i,g in enumerate(groups):
        path=folder/f'{g:05d}.npz'
        if path.exists():continue
        x,y,m=reader.read(g);alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
        latent,base=engine.extract(x,rows);xx=np.column_stack((latent,orderflow_features(x,rows))).astype(np.float32)
        assert xx.shape==(len(rows),DIM) and np.isfinite(xx).all()
        temp=path.with_suffix('.tmp.npz');np.savez(temp,x=xx,y=y[rows],base=base,scored=m[rows],alternate=alt[rows],rows=rows.astype(np.int16));os.replace(temp,path)
        if (i+1)%16==0 or i+1==len(groups):event('selection_cache','boost_selection_features',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    (RUN/'selection_cache_complete.json').write_text(json.dumps(dict(groups=len(groups),fingerprint=fingerprint()),indent=2))


if __name__=='__main__':
    threadpool_limits(limits=1,user_api='blas');parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['training','selection']);args=parser.parse_args();globals()[args.mode]()
