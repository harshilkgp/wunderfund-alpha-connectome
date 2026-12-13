"""Export numeric LightGBM trees into a self-contained CPU submission."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import argparse,json,shutil
import numpy as np
import lightgbm as lgb
from submission6.helpers.features import RUN

def export(name):
    stage=RUN/name/'submission'
    stage.mkdir(exist_ok=True)
    configs=[json.loads((RUN/name/f't{k}_selection.json').read_text())['config'] for k in range(2)]
    arrays={key:[] for key in ('roots','targets','left','right','features','thresholds','leaves')}
    def add(node):
        i=len(arrays['features'])
        for key in ('left','right','features'): arrays[key].append(-1)
        arrays['thresholds'].append(0.);arrays['leaves'].append(0.)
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
        model=lgb.Booster(model_file=str(RUN/name/f't{k}.txt'))
        for tree in model.dump_model()['tree_info']:
            arrays['roots'].append(add(tree['tree_structure']));arrays['targets'].append(k)
    values={key:np.array(value,dtype=np.float64 if key in ('thresholds','leaves') else np.int32) for key,value in arrays.items()}
    values.update(blends=np.array([c['blend'] for c in configs],np.float32),
                  scales=np.array([c['scale'] for c in configs],np.float32),
                  powers=np.array([c['power'] for c in configs],np.float32))
    np.savez(stage/'trees.npz',**values)
    shutil.copy2(ROOT/'runs/selection_v4/submission4_compiled/weights.npz',stage/'weights.npz')
    source=(ROOT/'submission3/helpers/compiled_solution.py').read_text()
    old='output[k] = scales[k]*np.sign(value[k])*np.abs(value[k])**powers[k]'
    assert old in source
    source=source.replace(old,'output[k] = value[k]')
    source=source.replace('return self.output.copy() if point.need_prediction else None',
                          'return self.output if point.need_prediction else None')
    (stage/'encoder.py').write_text(source)
    shutil.copy2(ROOT/'submission6/helpers/tree_solution.py',stage/'solution.py')
    metadata=dict(training=json.loads((RUN/name/'training.json').read_text()),targets=configs,
                  tree_count=len(arrays['roots']),node_count=len(arrays['features']),
                  previous_public_score=.65301,new_public_score='unknown')
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)
    return stage

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='pilot');args=p.parse_args();export(args.name)
