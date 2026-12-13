"""Replace existing weights in the confirmed architecture; add no runtime model."""
from core import *
from submission28.helpers.evaluate import candidates
from submission10.helpers.export import arrays as spectral_arrays
from submission14.helpers.bundle import head_arrays
import zipfile,ast


def export(config,stage):
    stage.mkdir(exist_ok=True,parents=True);files=[]
    archive=ROOT/'submission26.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    net=candidates()[config['name']]
    encoder=spectral();encoder.blocks[-1].load_state_dict(net.block.state_dict());encoder.norm.load_state_dict(net.norm.state_dict())
    np.savez_compressed(stage/'spectral_weights.npz',**spectral_arrays(encoder,normalizer()))
    c14=json.loads((ROOT/'runs/v14_fast_head/frozen_selection.json').read_text())
    np.savez_compressed(stage/'fast_head.npz',**head_arrays(net.head,c14))
    with np.load(stage/'neural_weights.npz') as z:weights={k:z[k] for k in z.files}
    state=net.neural.state_dict()
    for target,source in (('project','project.weight'),('bproject','project.bias'),('out','out.weight'),
                          ('bout','out.bias'),('skip','skip.weight'),('bskip','skip.bias')):
        weights[target]=state[source].numpy().astype(np.float32)
    np.savez_compressed(stage/'neural_weights.npz',**weights)
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    # Frozen upstream parameters must remain exactly the public-model values.
    with zipfile.ZipFile(archive) as z:
        import io
        with np.load(io.BytesIO(z.read('spectral_weights.npz'))) as old,np.load(stage/'spectral_weights.npz') as new:
            for key in ('embed','bembed','mean','std'):
                np.testing.assert_array_equal(new[key],old[key])
            for key in ('lnw','lnb','project','bproject','mix','bmix','direct','cr','ci','ar','ai','b'):
                np.testing.assert_array_equal(new[key][:3],old[key][:3])
            if config['mode']!='dynamics':
                for key in ('ar','ai','b'):np.testing.assert_array_equal(new[key],old[key])
            assert np.max(np.hypot(new['ar'],new['ai']))<1.
    return files


def load(stage,alias='memory_stage28'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net'):
        sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
