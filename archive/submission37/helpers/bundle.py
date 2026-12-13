"""All weights equal model36; replace activation evaluation only."""
from pathlib import Path
import sys,ast,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission37.helpers.core import *
from submission36.helpers.bundle import export as parent_export
from submission35.helpers.bundle import load


def export(config,stage):
    files=parent_export(config,stage);shutil.copy2(ROOT/'submission37/helpers/lookup_activations.py',stage/'fast_activations.py')
    with np.load(stage/'neural_weights.npz') as z:w={k:z[k] for k in z.files}
    w['project']=np.pad(w['project'],((0,0),(0,6)));w['skip']=np.pad(w['skip'],((0,0),(0,6)))
    np.savez_compressed(stage/'neural_weights.npz',**w)
    p=stage/'solution.py';source=p.read_text();needle='np.tanh(h[j]+bproject[j])';assert source.count(needle)==1
    assert source.count('for i in (2,4,6):')==1;source=source.replace('for i in (2,4,6):','for i in (4,6):')
    assert source.count('(922,64,128,2,2)')==1;source=source.replace('(922,64,128,2,2)','(928,64,128,2,2)')
    source='from fast_activations import fast_tanh\n'+source.replace(needle,'fast_tanh(h[j]+bproject[j])');ast.parse(source,feature_version=(3,11));p.write_text(source)
    return files
