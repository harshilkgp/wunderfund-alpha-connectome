"""Full-context Torch/ORT reference, independent of the cached audit features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission30.helpers.evaluate import *
from submission28.helpers.prepare import Frozen


class Reference:
    def __init__(self):
        self.frozen=Frozen();self.tree=lgb.Booster(model_file=str(ROOT/'runs/v25_deep_residual/broad_target0.txt'))
    def predict(self,x,y,mask):
        rows=np.arange(len(x),dtype=np.int64);frozen=self.frozen;d=frozen.extract(x,y,mask,rows,'valid')
        f=np.column_stack((d['n'],d['current'])).astype(np.float32)
        with torch.no_grad():raw=frozen.head(torch.from_numpy(f),torch.from_numpy(d['base9'])).numpy()
        base=d['base9'];p14=(base+np.array([.25,.125],np.float32)*(raw-base))*np.array([1.5,1.25],np.float32)
        packed=np.column_stack((f,d['hidden'],p14));z=np.clip((packed-frozen.mean)/frozen.std,-8,8)
        q=(np.rint(z*128)/128).astype(np.float32);tree=self.tree.predict(q,num_iteration=64,num_threads=1).astype(np.float32)
        linear=(z@frozen.coef[:,:922].T+frozen.coef[:,922]).astype(np.float32)
        pred=d['teacher'].copy();pred[:,0]=p14[:,0]+.25*(linear[:,0]+tree)
        return pred
