"""Reuse exact scored-parent export, substituting the922-feature callback."""
from pathlib import Path
import sys,shutil,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import ROOT
from submission21.helpers.bundle import export as export_parent,load


def export(model,config,stage):
    files=export_parent(model,config,stage)
    shutil.copy2(ROOT/'submission22/helpers/runtime.py',stage/'solution.py')
    ast.parse((stage/'solution.py').read_text(),feature_version=(3,11))
    return files
