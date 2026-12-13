"""Export the full-input64-unit head with inherited fast backbone activations."""
from pathlib import Path
import sys,zipfile,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission35.helpers.core import *
from submission35.helpers.activations import optimize


def selected(config):
    path=RUN/f"{config['mode']}_epoch_{config['epoch']}.pt";assert hashlib.sha256(path.read_bytes()).hexdigest()==config['checkpoint_sha256']
    torch.manual_seed(350624);net=Head(config['mode']);initial=net.state_dict();state=torch.load(path,map_location='cpu',weights_only=False)['ema']
    net.load_state_dict({k:initial[k]+config['factor']*(state[k]-initial[k]) for k in state});net.eval();return net


def export(config,stage):
    stage.mkdir(parents=True,exist_ok=True);archive=ROOT/'submission26.zip';files=[]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    net=selected(config);state=net.state_dict()
    with np.load(stage/'neural_weights.npz') as z:w={k:z[k] for k in z.files}
    w['new_weight'][1]=config['blend']
    for target,source in (('project','project.weight'),('bproject','project.bias'),('out','out.weight'),('bout','out.bias'),('skip','skip.weight'),('bskip','skip.bias')):w[target]=state[source].numpy().astype(np.float32)
    np.savez_compressed(stage/'neural_weights.npz',**w)
    p=stage/'solution.py';source=p.read_text()
    for old,new in {'for j in range(32):':'for j in range(64):','joint[j+32]':'joint[j+64]','(922,32,64,2,2)':'(922,64,128,2,2)'}.items():assert source.count(old)==1,old;source=source.replace(old,new)
    p.write_text(source);optimize(stage);files.append('fast_activations.py')
    with zipfile.ZipFile(archive) as z:
        for name in files:
            if name not in ('solution.py','legacy_gru.py','temporal_net.py','neural_weights.npz','fast_activations.py'):assert (stage/name).read_bytes()==z.read(name),name
            if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage,alias='full64_stage35'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net','fast_activations'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
