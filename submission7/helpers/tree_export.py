"""Export independent numeric LightGBM models for package integration."""
from pathlib import Path
import json
import numpy as np
import lightgbm as lgb

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v7_tree'


def export():
    arrays={k:[] for k in ('roots','targets','left','right','features','thresholds','leaves')}
    def add(node):
        i=len(arrays['features'])
        for k in ('left','right','features'):arrays[k].append(-1)
        arrays['thresholds'].append(0.)
        arrays['leaves'].append(0.)
        if 'leaf_value' in node:
            arrays['leaves'][i]=node['leaf_value']
        else:
            assert node['decision_type']=='<='
            arrays['features'][i]=node['split_feature']
            arrays['thresholds'][i]=node['threshold']
            arrays['left'][i]=add(node['left_child'])
            arrays['right'][i]=add(node['right_child'])
        return i
    for k in range(2):
        m=lgb.Booster(model_file=str(RUN/f't{k}.txt'))
        for tree in m.dump_model()['tree_info']:
            arrays['roots'].append(add(tree['tree_structure']))
            arrays['targets'].append(k)
    arrays={k:np.asarray(v,np.float64 if k in ('thresholds','leaves') else np.int32) for k,v in arrays.items()}
    np.savez_compressed(RUN/'trees.npz',**arrays)
    print(json.dumps({'trees':len(arrays['roots']),'nodes':len(arrays['features']),
                      'bytes':(RUN/'trees.npz').stat().st_size}))

if __name__=='__main__':export()
