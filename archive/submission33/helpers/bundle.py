"""Read existing CNN buffers in the native model26 callback."""
from pathlib import Path
import sys,zipfile,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission33.helpers.core import *


def export(config,stage):
    stage.mkdir(parents=True,exist_ok=True);archive=ROOT/'submission26.zip';files=[]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    path=RUN/f"{config['name']}.npz";assert hashlib.sha256(path.read_bytes()).hexdigest()==config['weights_sha256']
    with np.load(path) as z:residual={k:z[k] for k in z.files}
    with np.load(stage/'neural_weights.npz') as z:w={k:z[k] for k in z.files}
    w.update(residual_coef=residual['coef'],residual_bias=np.array([residual['bias']],np.float32),residual_blend=np.array([config['blend']],np.float32))
    np.savez_compressed(stage/'neural_weights.npz',**w)
    p=stage/'solution.py';source=p.read_text()
    for old,new in {"'new_weight')":"'new_weight','residual_coef','residual_bias','residual_blend')",
        'old_weight,new_weight=weights':'old_weight,new_weight,residual_coef,residual_bias,residual_blend=weights'}.items():
        assert source.count(old)==1;source=source.replace(old,new)
    point='\n\n_CLASSES={}';assert source.count(point)==1
    source=source.replace(point,'''\n    correction=residual_bias[0]
    for j in range(48):correction+=residual_coef[j]*parent.cnn[4][j]
    for j in range(344):correction+=residual_coef[48+j]*parent.cnn[2][j]
    result[1]+=residual_blend[0]*correction


_CLASSES={}''');p.write_text(source)
    with zipfile.ZipFile(archive) as z:
        for name in files:
            if name not in ('solution.py','neural_weights.npz'):assert (stage/name).read_bytes()==z.read(name),name
            if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
        import io
        with np.load(io.BytesIO(z.read('neural_weights.npz'))) as old,np.load(stage/'neural_weights.npz') as new:
            for key in old.files:np.testing.assert_array_equal(new[key],old[key])
    return files


def load(stage,alias='cnn_readout_stage33'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
