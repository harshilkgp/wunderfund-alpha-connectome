"""Independent complete Torch/ORT reference plus full-context CNN features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission33.helpers.core import *
from submission28.helpers.prepare import Frozen


class Reference:
    def __init__(self,config):self.frozen=Frozen();self.encoder=Encoder();self.config=config;self.weights=weights()[config['name']]
    def predict(self,x,y,mask):
        rows=np.arange(len(x),dtype=np.int64);d=self.frozen.extract(x,y,mask,rows,'valid');f=self.encoder.raw(x,rows)
        return apply(d['teacher'],f,self.weights,self.config['blend'])
