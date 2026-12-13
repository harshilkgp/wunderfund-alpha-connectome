"""Two final blend coefficients differ from the verified parent35 runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission36.helpers.core import *
from submission35.helpers.bundle import export as export_parent,load
from submission35.helpers.bundle import selected as parent_selected


def selected(config):return parent_selected(config['parent'])


def export(config,stage):
    files=export_parent(config['parent'],stage)
    with np.load(stage/'neural_weights.npz') as z:w={k:z[k] for k in z.files}
    w['old_weight'][0]=config['old_weight'];w['new_weight'][0]=config['neural_blend'];np.savez_compressed(stage/'neural_weights.npz',**w)
    return files
