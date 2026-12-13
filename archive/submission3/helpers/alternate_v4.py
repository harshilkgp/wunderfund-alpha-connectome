"""Audit frozen output settings on moments independent of the official mask."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import json
import numpy as np
import onnx
from onnx import numpy_helper
from threadpoolctl import threadpool_limits
from submission3.helpers.refine_features import initialize,prepare,extra_features
from submission3.helpers.package_v4 import shape_output
from utils import weighted_pearson

threadpool_limits(1)
transforms=initialize()
models={name:{v.name:numpy_helper.to_array(v) for v in onnx.load(ROOT/name/'model.onnx').graph.initializer}
        for name in ('submission3','submission4','submission5')}
settings={name:json.loads((ROOT/name/'MODEL.json').read_text()).get('targets') for name in models}
groups=np.random.default_rng(7026).permutation(np.arange(1,1873,2))[:32]
ys=[]
predictions={name:[] for name in models}
for group in groups:
    d=prepare(int(group),ROOT/'datasets/valid.parquet',transforms,False)
    f=np.concatenate([d['raw_features'],extra_features(d['x'],transforms['projection'])],axis=1)
    w=models['submission3']
    hidden=np.maximum(f@w['head_w0']+w['head_b0'],0)
    hidden=np.maximum(hidden@w['head_w1']+w['head_b1'],0)
    # The sample is fixed every twentieth required moment, regardless of is_scored.
    sample=np.arange(99,20000,20)
    ys.append(d['y'][sample])
    for name,w in models.items():
        p=d['raw_features']@w['trained_readout']+hidden@w['head_w2']+w['head_b2']
        if settings[name] is not None: p=shape_output(p,settings[name])
        predictions[name].append(p[sample])
y=np.concatenate(ys)
scores={name:[weighted_pearson(y[:,k],np.concatenate(p)[:,k]) for k in range(2)] for name,p in predictions.items()}
report=dict(audit_groups=groups.tolist(),sequences=32,rows=len(y),sampling='every 20th required moment, independent of official mask',
            scores=scores,means={name:float(np.mean(s)) for name,s in scores.items()},
            note='Diagnostic subset only; no hyperparameters selected using this result.')
(ROOT/'runs/selection_v4/alternate_moments.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
