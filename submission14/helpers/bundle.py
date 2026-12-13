"""Fold fixed input transforms, export numeric runtime weights and load stages."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission14.helpers.core import *
from submission10.helpers.export import arrays as spectral_arrays
import shutil,ast,importlib.util


def head_arrays(head,config):
    d={k:v.detach().numpy().astype(np.float64) for k,v in head.state_dict().items()};mean=d['mean'];std=d['std']
    current=d['current.weight']/std[96:];memory=d['memory.weight']/std[:96];skip=d['skip.weight']/std
    result=dict(current=current,bcurrent=d['current.bias']-current@mean[96:],memory=memory,bmemory=d['memory.bias']-memory@mean[:96],
      product=d['product.weight'],mix=d['mix.weight'],bmix=d['mix.bias'],out=d['out.weight'],bout=d['out.bias'],skip=skip,bskip=-(skip@mean),
      alpha=np.asarray([v['blend'] for v in config['targets']]),scales=np.asarray([v['scale'] for v in config['targets']]),powers=np.asarray([v['power'] for v in config['targets']]))
    return {k:np.asarray(v,np.float32) for k,v in result.items()}


def export(head,config,stage):
    stage.mkdir(exist_ok=True,parents=True);public=ROOT/'submission9';encoder=Encoder()
    np.savez_compressed(stage/'spectral_weights.npz',**spectral_arrays(encoder.net,encoder.norm));np.savez_compressed(stage/'fast_head.npz',**head_arrays(head,config))
    shutil.copy2(ROOT/'submission14/helpers/runtime.py',stage/'solution.py');shutil.copy2(ROOT/'submission14/helpers/spectral_features.py',stage/'spectral_net.py')
    shutil.copy2(public/'solution.py',stage/'backbone.py')
    names=['legacy_gru.py','temporal_net.py','legacy_weights.npz','network_weights.npz','stack.npz']
    for name in names:shutil.copy2(public/name,stage/name)
    files=['solution.py','backbone.py','spectral_net.py','spectral_weights.npz','fast_head.npz']+names
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage):
    for name in ('legacy_gru','temporal_net','backbone','spectral_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('fast_stage_'+stage.name,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)
