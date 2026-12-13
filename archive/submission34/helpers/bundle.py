"""Export a target1 specialist, preserving the confirmed backbone and target0."""
from pathlib import Path
import sys,zipfile,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission34.helpers.core import *


def selected(config):
    path=RUN/f"{config['mode']}_epoch_{config['epoch']}.pt";assert hashlib.sha256(path.read_bytes()).hexdigest()==config['checkpoint_sha256']
    net=Head(config['mode']);net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['ema']);net.eval();return net


def export(config,stage):
    stage.mkdir(parents=True,exist_ok=True);archive=ROOT/'submission26.zip';files=[]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    net=selected(config);state=net.state_dict();indices=state['indices'].numpy()
    with np.load(stage/'neural_weights.npz') as z:w={k:z[k] for k in z.files}
    w['mean']=w['mean'][indices];w['std']=w['std'][indices];w['new_weight'][1]=config['blend']
    for target,source in (('project','project.weight'),('bproject','project.bias'),('out','out.weight'),('bout','out.bias'),('skip','skip.weight'),('bskip','skip.bias')):w[target]=state[source].numpy().astype(np.float32)
    if config['mode']=='sparse64':w['used']=indices.astype(np.int32)
    np.savez_compressed(stage/'neural_weights.npz',**w)
    if config['mode']=='sparse64':
        p=stage/'solution.py';source=p.read_text();substitutions={
            "'new_weight')":"'new_weight','used')",'old_weight,new_weight=weights':'old_weight,new_weight,used=weights',
            'for j in range(922):':'for j in range(len(z)):', 'raw[j]-mean[j]':'raw[used[j]]-mean[j]',
            'for j in range(32):':'for j in range(len(h)):', 'joint[j+32]':'joint[j+len(h)]',
            'weights=[np.ascontiguousarray(z[k],np.float32) for k in NAMES]':"weights=[np.ascontiguousarray(z[k],np.int32 if k=='used' else np.float32) for k in NAMES]",
            'self.state=tuple(np.zeros(n,np.float32) for n in (922,32,64,2,2))':'size=weights[2].shape[1];rank=weights[2].shape[0]\n        self.state=tuple(np.zeros(n,np.float32) for n in (size,rank,rank*2,2,2))'}
        for old,new in substitutions.items():assert source.count(old)==1,old;source=source.replace(old,new)
        p.write_text(source)
    with zipfile.ZipFile(archive) as z:
        for name in files:
            if name not in ('solution.py','neural_weights.npz'):assert (stage/name).read_bytes()==z.read(name),name
            if name=='solution.py' and config['mode']=='full32':assert (stage/name).read_bytes()==z.read(name)
            if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage,alias='specialist_stage34'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
