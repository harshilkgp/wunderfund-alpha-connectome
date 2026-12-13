"""Add a small quadratic form to model26's existing native readout."""
from pathlib import Path
import sys,zipfile,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission32.helpers.core import *


def export(config,stage):
    stage.mkdir(parents=True,exist_ok=True);archive=ROOT/'submission26.zip';files=[]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    path=RUN/f"{config['name']}.npz";assert hashlib.sha256(path.read_bytes()).hexdigest()==config['weights_sha256']
    with np.load(path) as z:cross={k:z[k] for k in z.files}
    with np.load(stage/'neural_weights.npz') as z:w={k:z[k] for k in z.files}
    if not config['name'].startswith('full_'):
        assert np.count_nonzero(cross['quadratic']-np.diag(np.diag(cross['quadratic'])))==0
        out=w['out'].astype(np.float64);bout=w['bout'].astype(np.float64);multiplier=4*config['blend']
        out[1,:32]+=multiplier*cross['linear'];out[1,32:]+=multiplier*np.diag(cross['quadratic']);bout[1]+=multiplier*float(cross['bias'])
        w['out']=out.astype(np.float32);w['bout']=bout.astype(np.float32);np.savez_compressed(stage/'neural_weights.npz',**w)
        with zipfile.ZipFile(archive) as z:
            for name in files:
                if name!='neural_weights.npz':assert (stage/name).read_bytes()==z.read(name),name
                if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
            import io
            with np.load(io.BytesIO(z.read('neural_weights.npz'))) as old:
                for key in old.files:
                    if key not in ('out','bout'):np.testing.assert_array_equal(w[key],old[key])
                np.testing.assert_array_equal(w['out'][0],old['out'][0]);assert w['bout'][0]==old['bout'][0]
        return files
    w.update(quadratic=cross['quadratic'],cross_linear=cross['linear'],cross_bias=np.array([cross['bias']],np.float32),cross_blend=np.array([config['blend']],np.float32))
    np.savez_compressed(stage/'neural_weights.npz',**w)
    p=stage/'solution.py';source=p.read_text()
    substitutions={"'new_weight')":"'new_weight','quadratic','cross_linear','cross_bias','cross_blend')",
        'z,h,joint,delta,skip=state':'z,h,joint,delta,skip,crossed=state',
        'old_weight,new_weight=weights':'old_weight,new_weight,quadratic,cross_linear,cross_bias,cross_blend=weights',
        'for i in (2,4,6):':'for i in (2,4,6,10):','(922,32,64,2,2)':'(922,32,64,2,2,32)'}
    for old,new in substitutions.items():assert source.count(old)==1,old;source=source.replace(old,new)
    point='\n\n_CLASSES={}';assert source.count(point)==1
    source=source.replace(point,'''\n    np.dot(quadratic,h,crossed)
    correction=cross_bias[0]
    for j in range(32):correction+=h[j]*crossed[j]
    for j in range(32):correction+=h[j]*cross_linear[j]
    result[1]+=cross_blend[0]*correction


_CLASSES={}''');p.write_text(source)
    with zipfile.ZipFile(archive) as z:
        for name in files:
            if name not in ('solution.py','neural_weights.npz'):assert (stage/name).read_bytes()==z.read(name),name
            if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
        import io
        with np.load(io.BytesIO(z.read('neural_weights.npz'))) as old,np.load(stage/'neural_weights.npz') as new:
            for key in old.files:np.testing.assert_array_equal(new[key],old[key])
    return files


def load(stage,alias='regularized_stage32'):
    for name in ('solution','parent23','parent14','backbone','legacy_gru','temporal_net','spectral_net'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        import importlib.util
        spec=importlib.util.spec_from_file_location(alias,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.PredictionModel()
    finally:sys.path.pop(0)
