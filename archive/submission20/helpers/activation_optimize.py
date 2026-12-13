"""Use tested activation kernels in exported GRU/CNN loops only."""
from pathlib import Path
import shutil,ast


def optimize(stage):
    path=stage/'legacy_gru.py';source=path.read_text()
    old='np.float32(1)/(np.float32(1)+np.exp(-(a[i]+b[i]+q[i]+b[384+i])))';assert old in source
    source=source.replace(old,'fast_sigmoid(a[i]+b[i]+q[i]+b[384+i])')
    old='np.float32(1)/(np.float32(1)+np.exp(-(a[128+i]+b[128+i]+q[128+i]+b[512+i])))';assert old in source
    source=source.replace(old,'fast_sigmoid(a[128+i]+b[128+i]+q[128+i]+b[512+i])').replace('np.tanh(','fast_tanh(')
    source=source.replace('@njit\ndef gru',"@njit(fastmath={'contract','reassoc'})\ndef gru",1)
    source='from fast_activations import fast_sigmoid,fast_tanh\n'+source;ast.parse(source,feature_version=(3,11));path.write_text(source)
    path=stage/'temporal_net.py';source=path.read_text();old='np.float32(1)/(np.float32(1)+np.exp(-b))';assert old in source
    source=source.replace(old,'fast_sigmoid(b)').replace('np.tanh(a)','fast_tanh(a)').replace('@njit\ndef advance',"@njit(fastmath={'contract','reassoc'})\ndef advance",1)
    source='from fast_activations import fast_sigmoid,fast_tanh\n'+source;ast.parse(source,feature_version=(3,11));path.write_text(source)
    shutil.copy2(Path(__file__).with_name('fast_activations.py'),stage/'fast_activations.py');return ['fast_activations.py']
