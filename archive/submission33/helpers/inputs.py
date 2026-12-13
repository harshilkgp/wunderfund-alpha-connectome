"""Reuse fixed baseline features and compute only the additional CNN buffers."""
from pathlib import Path
import sys,threading
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission33.helpers.core import *
from concurrent.futures import ThreadPoolExecutor


class Inputs:
    def __init__(self):self.local=threading.local();self.folder=RUN/'valid_features';self.folder.mkdir(exist_ok=True)
    def get(self,g):
        torch.set_flush_denormal(True)
        with np.load(FEATURES/f'{g:05d}.npz') as z:d={k:z[k] for k in z.files}
        path=self.folder/f'{g:05d}.npz'
        if path.exists():
            with np.load(path) as z:d['f']=z['f']
            return d
        if not hasattr(self.local,'encoder'):self.local.encoder=Encoder()
        if g%4==2:
            with np.load(BASE/f'valid_inputs/{g:05d}.npz') as z:rows=z['rows']
            with np.load(CNN/f'valid_cnn/{g:05d}.npz') as z:cached={k:z[k] for k in ('h5','cnn_current')}
            f=self.local.encoder.cached(cached,rows)
        else:
            if not hasattr(self.local,'reader'):self.local.reader=Reader('valid')
            x,y,m=self.local.reader.read(g);alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
            np.testing.assert_array_equal(y[rows],d['y']);np.testing.assert_array_equal(m[rows],d['scored'])
            f=self.local.encoder.raw(x,rows)
        assert len(f)==len(d['q']);d['f']=f
        if g%4==2:np.savez(path,f=f)
        return d


def stream(groups):
    inputs=Inputs()
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={i:pool.submit(inputs.get,g) for i,g in enumerate(groups[:4])}
        for i,g in enumerate(groups):
            d=tasks.pop(i).result()
            if i+4<len(groups):tasks[i+4]=pool.submit(inputs.get,groups[i+4])
            yield g,d
