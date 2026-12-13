"""Full-context independent Torch/ORT reference for the selected specialist."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission34.helpers.core import *
from submission34.helpers.bundle import selected
from submission28.helpers.prepare import Frozen


class Reference:
    def __init__(self,config):self.frozen=Frozen();self.config=config;self.net=selected(config)
    def predict(self,x,y,mask):
        frozen=self.frozen;rows=np.arange(len(x),dtype=np.int64);d=frozen.extract(x,y,mask,rows,'valid')
        f=np.column_stack((d['n'],d['current'])).astype(np.float32)
        with torch.no_grad():raw=frozen.head(torch.from_numpy(f),torch.from_numpy(d['base9'])).numpy()
        base=d['base9'];p14=(base+np.array([.25,.125],np.float32)*(raw-base))*np.array([1.5,1.25],np.float32)
        packed=np.column_stack((f,d['hidden'],p14));z=np.clip((packed-frozen.mean)/frozen.std,-8,8);q=(np.rint(z*128)/128).astype(np.float32)
        with torch.no_grad():delta=self.net(torch.from_numpy(q)).numpy()[:,1]
        pred=d['teacher'].copy();pred[:,1]=p14[:,1]+np.float32(self.config['blend'])*delta;return pred
