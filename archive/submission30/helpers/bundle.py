"""Replace the target0 forest, preserving all neural network weights."""
from pathlib import Path
import sys,zipfile,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission30.helpers.evaluate import *
from submission23.helpers.core import fixed


def export(config,stage):
    stage.mkdir(parents=True,exist_ok=True);archive=ROOT/'submission26.zip';files=[]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    model=ROOT/'runs/v25_deep_residual/broad_target0.txt';assert hashlib.sha256(model.read_bytes()).hexdigest()==config['model_sha256']
    booster=lgb.Booster(model_file=str(model));f,t,l=heaps([booster,booster],64)
    original=f[0];used=np.unique(original);mean,std,coef=fixed()
    with np.load(stage/'tree_weights.npz') as z:w={k:z[k] for k in z.files}
    w.update(targets=np.zeros(64,np.int32),features=np.searchsorted(used,original).astype(np.int16),
        thresholds=t[0],leaves=l[0],used=used.astype(np.int32),mean=mean[used],std=std[used])
    np.savez_compressed(stage/'tree_weights.npz',**w)
    p=stage/'parent23.py';source=p.read_text();needle='        values[targets[t]]+=leaves[t,node-15]'
    assert source.count(needle)==1
    branch='        node=2*node+1+np.int32(q[features[t,node]]>thresholds[t,node])\n'
    source=source.replace(needle,branch*2+'        values[targets[t]]+=leaves[t,node-63]')
    source=source.replace('Complete depth-four heaps','Complete depth-six heaps');p.write_text(source)
    with zipfile.ZipFile(archive) as z:
        for name in files:
            if name not in ('tree_weights.npz','parent23.py'):assert (stage/name).read_bytes()==z.read(name),name
            if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage,alias='forest_stage30'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
