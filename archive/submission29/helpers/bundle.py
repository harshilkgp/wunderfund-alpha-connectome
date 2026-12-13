"""Replace existing CNN/readout weights in the confirmed runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission29.helpers.core import *
from submission29.helpers.evaluate import candidates
from submission14.helpers.bundle import head_arrays
import zipfile,ast,io


def export(config,stage):
    stage.mkdir(exist_ok=True,parents=True);files=[];archive=ROOT/'submission26.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    net=candidates()[config['name']]
    with np.load(stage/'network_weights.npz') as z:weights={k:z[k] for k in z.files}
    s={k:v.detach().numpy() for k,v in net.state_dict().items()}
    weights['conv'][-1]=np.concatenate((s['block.conv.weight'][:,:,0],s['block.conv.weight'][:,:,1]),axis=1)
    weights['bconv'][-1]=s['block.conv.bias']
    weights['lnw'][-2]=s['block.norm.weight'];weights['lnb'][-2]=s['block.norm.bias']
    weights['lnw'][-1]=s['norm.weight'];weights['lnb'][-1]=s['norm.bias']
    for target,source in (('head','head.weight'),('bhead','head.bias'),('skip','skip.weight'),('bskip','skip.bias')):weights[target]=s[source]
    np.savez_compressed(stage/'network_weights.npz',**weights)
    if config['mode']=='joint':
        c14=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text())
        np.savez_compressed(stage/'fast_head.npz',**head_arrays(net.decoder.head,c14))
        with np.load(stage/'neural_weights.npz') as z:weights={k:z[k] for k in z.files}
        state=net.decoder.neural.state_dict()
        for target,source in (('project','project.weight'),('bproject','project.bias'),('out','out.weight'),('bout','out.bias'),('skip','skip.weight'),('bskip','skip.bias')):
            weights[target]=state[source].numpy().astype(np.float32)
        np.savez_compressed(stage/'neural_weights.npz',**weights)
    with zipfile.ZipFile(archive) as z:
        for name in files:
            if name.endswith('.py'):
                assert (stage/name).read_bytes()==z.read(name);ast.parse((stage/name).read_text(),feature_version=(3,11))
            if name in ('spectral_weights.npz','legacy_weights.npz','stack.npz','residual_weights.npz'):
                assert (stage/name).read_bytes()==z.read(name)
        with np.load(io.BytesIO(z.read('network_weights.npz'))) as old,np.load(stage/'network_weights.npz') as new:
            for key in ('mean','std','embed','bembed','dilations','offsets','scales','powers'):np.testing.assert_array_equal(new[key],old[key])
            for key in ('conv','bconv'):np.testing.assert_array_equal(new[key][:5],old[key][:5])
            for key in ('lnw','lnb'):np.testing.assert_array_equal(new[key][:5],old[key][:5])
    return files


def load(stage,alias='cnn_stage29'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
