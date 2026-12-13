"""Fuse two causal scalar EMA states into the unchanged public23 kernel."""
from core import *
import ast


def export(config,stage):
    stage.mkdir(exist_ok=True,parents=True);files=[]
    with zipfile.ZipFile(ROOT/'submission7.zip') as z:
        for name in z.namelist():
            if name.endswith(('.py','.npz')):(stage/name).write_bytes(z.read(name));files.append(name)
    with np.load(stage/'tree_weights.npz') as z:weights={k:z[k] for k in z.files}
    weights['filter_alpha']=2./(np.asarray(config['spans'],np.float64)+1.)
    weights['filter_mix']=np.asarray(config['mixes'],np.float32)
    np.savez_compressed(stage/'tree_weights.npz',**weights)
    source=(stage/'solution.py').read_text()
    old="'thresholds','leaves')";assert old in source
    source=source.replace(old,"'thresholds','leaves','filter_alpha','filter_mix')")
    old='targets,features,thresholds,leaves=weights';assert old in source
    source=source.replace(old,'targets,features,thresholds,leaves,filter_alpha,filter_mix=weights')
    source=source.replace('raw,q,lin,values=state','raw,q,lin,values,filtered=state')
    old='delta=np.float32(np.float64(lin[k])+values[k]);result[k]=parent_result[k]+alpha[k]*delta';assert old in source
    source=source.replace(old,'''delta=np.float32(np.float64(lin[k])+values[k])
        value=parent_result[k]+alpha[k]*delta
        if step==0:filtered[k]=np.float64(value)
        filtered[k]=filter_alpha[k]*np.float64(value)+(1.-filter_alpha[k])*filtered[k]
        result[k]=value+filter_mix[k]*(np.float32(filtered[k])-value)''')
    old='self.state=(self.raw,self.quantized,np.zeros(2,np.float32),np.zeros(2,np.float64))';assert old in source
    source=source.replace(old,'self.state=(self.raw,self.quantized,np.zeros(2,np.float32),np.zeros(2,np.float64),np.zeros(2,np.float64))')
    (stage/'solution.py').write_text(source)
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files
