"""Export the compact student using public15's original recurrent calculations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission20.helpers.core import *
from submission16.helpers.core import parent_head,PARENT
from submission15.helpers.bundle import export as export_parent
from submission19.helpers.vectorize import optimize
from submission20.helpers.activation_optimize import optimize as optimize_activations
import shutil,ast,importlib.util


def export(state,config,stage):
    files=export_parent(parent_head(),PARENT,stage);shutil.copy2(stage/'solution.py',stage/'parent15.py');shutil.copy2(ROOT/'submission20/helpers/runtime.py',stage/'solution.py')
    mean=state['mean'].astype(np.float64);std=state['std'].astype(np.float64);linear=state['coef'][:456].astype(np.float64)/std;bias=state['coef'][456]-linear@mean
    np.savez_compressed(stage/'student_weights.npz',low=(mean-8*std).astype(np.float32),high=(mean+8*std).astype(np.float32),linear=linear.astype(np.float32)[None],bias=np.asarray([bias],np.float32),blend=np.asarray([config['blend']],np.float32),map_x=CURVE['x'],map_y=CURVE['y'],map_blend=np.asarray(C18['blends'],np.float32))
    files+=['parent15.py','student_weights.npz']
    shutil.copy2(ROOT/'submission20/helpers/student_linear.py',stage/'student_linear.py');files+=['student_linear.py']
    path=stage/'parent15.py';source=path.read_text();assert 'def __init__(self):' in source and '        self.kernel=create_kernel' in source
    source=source.replace('def __init__(self):','def __init__(self,build_kernel=True):',1).replace('        self.kernel=create_kernel','        if build_kernel:self.kernel=create_kernel',1);path.write_text(source)
    optimization=dict(original_backbone_blas_and_activation_kernels=True,unnecessary_parent_kernel_not_constructed=True,parent_and_student_native_call_layers_flattened=True,scalar_student_reduction=True,learned_weights_unchanged=True)
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files,optimization


def load(stage):
    for name in ('parent15','legacy_gru','temporal_net','backbone','spectral_net','fast_readout','native_math','student_linear'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('distilled_stage_'+stage.name,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)
