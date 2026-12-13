"""Extend the exact scored model14 archive, preserving every frozen weight."""
from pathlib import Path
import sys,ast,hashlib,zipfile,importlib.util
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import *
import shutil


def arrays(model,config):
    d={k:v.detach().numpy().astype(np.float64) for k,v in model.state_dict().items()}
    mean=d['mean'];std=d['std'];project=d['project.weight']/std
    skip=d.get('skip.weight',np.zeros((2,DIM)))/std
    result=dict(low=mean-8*std,high=mean+8*std,project=project,
                bproject=d['project.bias']-project@mean,readout=d['readout.weight'],
                breadout=d['readout.bias'],skip=skip,bskip=-(skip@mean),
                blend=np.asarray(config['blends']),distribution=np.asarray([config['family']=='distribution']))
    return {k:np.asarray(v,np.float32) for k,v in result.items()}


def export(model,config,stage):
    stage.mkdir(exist_ok=True,parents=True)
    archive=ROOT/'submission14.zip'
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest=='5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414'
    files=[]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            assert '/' not in name and '\\' not in name
            if name.endswith('.py') or name.endswith('.npz'):
                target='parent14.py' if name=='solution.py' else name
                (stage/target).write_bytes(z.read(name));files.append(target)
    path=stage/'parent14.py';s=path.read_text()
    assert s.count('    def __init__(self):')==1
    s=s.replace('    def __init__(self):','    def __init__(self,build_kernel=True):')
    old='        self.kernel=create_kernel('
    assert s.count(old)==1
    s=s.replace(old,'        if build_kernel:self.kernel=create_kernel(')
    path.write_text(s)
    np.savez_compressed(stage/'quadratic_weights.npz',**arrays(model,config))
    shutil.copy2(ROOT/'submission21/helpers/runtime.py',stage/'solution.py')
    files+=['solution.py','quadratic_weights.npz']
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage):
    for name in ('legacy_gru','temporal_net','backbone','spectral_net','parent14'):
        sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('broad_stage_'+stage.name,stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
