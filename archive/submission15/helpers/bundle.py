"""Export all frozen weights; only one expensive GRU pair is required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission15.helpers.core import *
from submission14.helpers.bundle import head_arrays
from submission10.helpers.export import arrays as spectral_arrays
import shutil,ast,importlib.util


def export(head,config,stage):
    stage.mkdir(parents=True,exist_ok=True);states,_=joint_candidates();joint=JointNet();joint.load_state_dict(states[config['joint_state']]);joint.eval();encoder=Encoder()
    np.savez_compressed(stage/'legacy_weights.npz',**joint.export_grus())
    def n(value):return value.detach().numpy().copy()
    np.savez_compressed(stage/'joint_weights.npz',coef=n(joint.combine_weight),bias=n(joint.combine_bias),adapt0=n(joint.adapt[0].weight),adapt_b0=n(joint.adapt[0].bias),adapt1=n(joint.adapt[3].weight),adapt_b1=n(joint.adapt[3].bias),
      scales=np.asarray(config['joint_calibration']['scales'],np.float32),powers=np.asarray(config['joint_calibration']['powers'],np.float32))
    np.savez_compressed(stage/'spectral_weights.npz',**spectral_arrays(encoder.net,encoder.norm));np.savez_compressed(stage/'fast_head.npz',**head_arrays(head,config))
    shutil.copy2(ROOT/'submission15/helpers/runtime.py',stage/'solution.py');shutil.copy2(ROOT/'submission11/helpers/runtime.py',stage/'backbone.py')
    shutil.copy2(ROOT/'submission14/helpers/spectral_features.py',stage/'spectral_net.py')
    for name in ('legacy_gru.py','temporal_net.py','network_weights.npz'):shutil.copy2(ROOT/'submission9'/name,stage/name)
    # Reuse the exact independently tested head kernel, without importing the
    # public9-specific wrapper that contains it in development.
    source=(ROOT/'submission14/helpers/runtime.py').read_text();tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='head_advance')
    lines=source.splitlines();start=min([node.lineno]+[d.lineno for d in node.decorator_list])-1
    (stage/'fast_readout.py').write_text('import numpy as np\nfrom numba import njit\n\n'+'\n'.join(lines[start:node.end_lineno])+'\n')
    files=['solution.py','backbone.py','spectral_net.py','fast_readout.py','legacy_gru.py','temporal_net.py','legacy_weights.npz','network_weights.npz','joint_weights.npz','spectral_weights.npz','fast_head.npz']
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage):
    for name in ('legacy_gru','temporal_net','backbone','spectral_net','fast_readout'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('combined_stage_'+stage.name,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)
