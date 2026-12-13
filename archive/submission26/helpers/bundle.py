"""Preserve the scored archive and add only the selected readout weights."""
from core import *
import zipfile,shutil,ast


def export(config,stage):
    stage.mkdir(exist_ok=True,parents=True)
    files=[]
    with zipfile.ZipFile(ROOT/'submission7.zip') as z:
        for name in z.namelist():
            if not name.endswith(('.py','.npz')):continue
            dest='parent23.py' if name=='solution.py' else name
            (stage/dest).write_bytes(z.read(name));files.append(dest)
    # A zero old-correction weight makes that target's old trees unconsumed.
    # Remove only those trees; the retained target's accumulation order stays
    # unchanged, as do all backbone and shared feature weights.
    with np.load(stage/'tree_weights.npz') as z:old={k:z[k] for k in z.files}
    keep=np.asarray(config['old_weights'])[old['targets']]!=0
    positions=np.unique(old['features'][keep])
    old['features']=np.searchsorted(positions,old['features'][keep]).astype(np.int16)
    for key in ('targets','thresholds','leaves'):old[key]=old[key][keep]
    for key in ('used','mean','std'):old[key]=old[key][positions]
    np.savez_compressed(stage/'tree_weights.npz',**old)
    model=models()[config['epoch']]
    state=model.state_dict();mean,std,coef=fixed()
    weights=dict(mean=mean,std=std,project=state['project.weight'].numpy(),bproject=state['project.bias'].numpy(),
                 out=state['out.weight'].numpy(),bout=state['out.bias'].numpy(),skip=state['skip.weight'].numpy(),
                 bskip=state['skip.bias'].numpy(),old_weight=np.asarray(config['old_weights'],np.float32),
                 new_weight=np.asarray(config['blends'],np.float32))
    np.savez_compressed(stage/'neural_weights.npz',**weights);files.append('neural_weights.npz')
    shutil.copy2(Path(__file__).with_name('runtime.py'),stage/'solution.py');files.append('solution.py')
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files
