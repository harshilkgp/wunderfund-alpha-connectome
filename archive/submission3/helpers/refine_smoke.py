"""Early export equivalence check; never creates the final submission."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util
import shutil
import numpy as np
import torch
from submission3.helpers.refine_features import ROOT,RUN,initialize,prepare
from submission3.helpers.refine_train import ResidualHead
from submission3.helpers.refine_export import export_head,gru_source,dynamic_backbone
from submission2.helpers.improve_model import extract
from submission2.helpers.fuse_readout import fuse
from utils import DataPoint

torch.set_num_threads(1)
transforms=initialize()
state=torch.load(RUN/'training.pt',map_location='cpu',weights_only=False)
data=prepare(0,ROOT/'datasets/valid.parquet',transforms,False)
for key in ('ema_h','ema_g'):
    stage=RUN/f'smoke_{key}'
    stage.mkdir(exist_ok=True)
    shutil.copy2(ROOT/'submission3/helpers/refined_solution.py',stage/'solution.py')
    if key=='ema_h':
        export_head(state[key],transforms,stage/'model.onnx')
        np.save(stage/'projection.npy',transforms['projection'])
        head=ResidualHead().eval()
        head.load_state_dict(state[key])
        with torch.no_grad():
            expected=data['reference'][:1000]+head(torch.from_numpy(data['features'][:1000])).numpy()
    else:
        source=gru_source(state[key],stage/'source.onnx')
        f,_=extract(dynamic_backbone(source),data['x'])
        expected=(f@transforms['coef'])[:1000]
        fuse(source,stage/'model.onnx',transforms['coef'])
    spec=importlib.util.spec_from_file_location(key,stage/'solution.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.PredictionModel()
    predictions=[]
    for step,x in enumerate(data['x'][:1000]):
        value=model.predict(DataPoint(0,step,step>=99,x))
        if step>=99: predictions.append(value)
        else: assert value is None
    actual=np.stack(predictions)
    np.testing.assert_allclose(actual,expected[99:],atol=2e-4,rtol=2e-4)
    print(key,'export maximum difference',float(np.max(np.abs(actual-expected[99:]))),flush=True)
