"""Flat, self-contained CPU artifact for the latent readout."""
from .core import *
import ast,shutil,importlib.util


def export(model,config,stage):
    stage.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/'submission12/helpers/runtime.py',stage/'solution.py')
    files=['solution.py','legacy_gru.py','temporal_net.py','legacy_weights.npz','network_weights.npz','fusion_weights.npz']
    for name in files[1:-1]:shutil.copy2(BASE/name,stage/name)
    def n(x):return x.detach().numpy().copy()
    with np.load(BASE/'stack.npz') as z:base={k:z[k] for k in z.files}
    np.savez_compressed(stage/'fusion_weights.npz',coef=base['coef'],bias=base['bias'],base_scales=base['scales'],base_powers=base['powers'],
      mean=n(model.mean),std=n(model.std),w0=n(model.l0.weight),b0=n(model.l0.bias),w1=n(model.l1.weight),b1=n(model.l1.bias),
      w2=n(model.l2.weight),b2=n(model.l2.bias),skip=n(model.skip.weight),scales=np.asarray(config.get('scales',[1,1]),np.float32),
      powers=np.asarray(config.get('powers',[1,1]),np.float32))
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage):
    for name in ('legacy_gru','temporal_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('latent_'+stage.name,stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)
