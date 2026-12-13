"""Export frozen15 once and add a small state-conditioned decoder."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission16.helpers.core import *
from submission15.helpers.bundle import export as export_parent
import shutil, ast, importlib.util


def arrays(head,config):
    def n(v):return v.detach().numpy().copy()
    assert config['blends'][0]==0,'This specialization preserves the frozen zero-correction target0'
    mean=n(head.mean).astype(np.float64);std=n(head.std).astype(np.float64)
    w=np.concatenate((n(head.l0.weight),n(head.skip.weight)[1:2])).astype(np.float64)/std
    bias=np.r_[n(head.l0.bias),0.].astype(np.float64)-w@mean
    return dict(low=(mean-8*std).astype(np.float32),high=(mean+8*std).astype(np.float32),w0=w.astype(np.float32),b0=bias.astype(np.float32),w1=n(head.l1.weight),b1=n(head.l1.bias),
                out=n(head.out.weight)[[1,3,5,7]],bout=n(head.out.bias)[[1,3,5,7]],blend=np.asarray(config['blends'],np.float32),
                map_x=np.asarray([[-2,2],[-2,2]],np.float32),map_y=np.asarray([[-2,2],[-2,2]],np.float32),map_blend=np.zeros(2,np.float32))


def export(head,config,stage):
    files=export_parent(parent_head(),PARENT,stage)
    shutil.copy2(stage/'solution.py',stage/'parent15.py')
    shutil.copy2(ROOT/'submission16/helpers/runtime.py',stage/'solution.py')
    np.savez_compressed(stage/'conditional_weights.npz',**arrays(head,config))
    files+=['parent15.py','conditional_weights.npz']
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage):
    for name in ('parent15','legacy_gru','temporal_net','backbone','spectral_net','fast_readout'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('conditional_stage_'+stage.name,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)
