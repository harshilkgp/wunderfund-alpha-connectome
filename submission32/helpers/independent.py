"""Full-context independent reference for the new hidden interaction layer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission32.helpers.core import *
from submission28.helpers.prepare import Frozen


class Reference:
    def __init__(self,config):self.frozen=Frozen();self.config=config;self.weights=weights()[config['name']]
    def predict(self,x,y,mask):
        frozen=self.frozen;rows=np.arange(len(x),dtype=np.int64);d=frozen.extract(x,y,mask,rows,'valid')
        f=np.column_stack((d['n'],d['current'])).astype(np.float32)
        with torch.no_grad():raw=frozen.head(torch.from_numpy(f),torch.from_numpy(d['base9'])).numpy()
        base=d['base9'];p14=(base+np.array([.25,.125],np.float32)*(raw-base))*np.array([1.5,1.25],np.float32)
        packed=np.column_stack((f,d['hidden'],p14));z=np.clip((packed-frozen.mean)/frozen.std,-8,8);q=np.rint(z*128).astype(np.int16)
        h,_=hidden(frozen.neural,q);return apply(d['teacher'],h,self.weights,self.config['blend'])
