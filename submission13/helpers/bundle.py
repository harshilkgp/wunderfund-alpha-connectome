"""Export numeric tree arrays and import a standalone stage."""
from common import *
import shutil,ast,importlib.util


def export(config,stage,model_paths=None):
    import lightgbm as lgb
    stage.mkdir(parents=True,exist_ok=True);public=ROOT/'submission9';files=['solution.py','backbone.py','legacy_gru.py','temporal_net.py','legacy_weights.npz','network_weights.npz','stack.npz','orderflow.py','trees.npz']
    shutil.copy2(ROOT/'submission13/helpers/runtime.py',stage/'solution.py');shutil.copy2(public/'solution.py',stage/'backbone.py')
    shutil.copy2(ROOT/'submission7/helpers/tree_runtime.py',stage/'orderflow.py')
    for name in files[2:7]:shutil.copy2(public/name,stage/name)
    arrays={k:[] for k in ('roots','targets','left','right','features','thresholds','leaves')}
    def add(node):
        i=len(arrays['features'])
        for key in ('left','right','features'):arrays[key].append(-1)
        arrays['thresholds'].append(0.);arrays['leaves'].append(0.)
        if 'leaf_value' in node:arrays['leaves'][i]=node['leaf_value']
        else:
            assert node['decision_type']=='<=';arrays['features'][i]=node['split_feature'];arrays['thresholds'][i]=float(node['threshold'])
            arrays['left'][i]=add(node['left_child']);arrays['right'][i]=add(node['right_child'])
        return i
    for k,cfg in enumerate(config['targets']):
        if not cfg['blend']:continue
        path=model_paths[k] if model_paths is not None else RUN/f"{cfg['objective']}_t{k}.txt"
        model=lgb.Booster(model_file=str(path))
        for tree in model.dump_model(num_iteration=cfg['trees'])['tree_info']:
            arrays['roots'].append(add(tree['tree_structure']));arrays['targets'].append(k)
    packed={k:np.asarray(v,np.float64 if k in ('thresholds','leaves') else np.int32) for k,v in arrays.items()}
    packed.update(alpha=np.asarray([v['blend'] for v in config['targets']],np.float32),scales=np.asarray([v['scale'] for v in config['targets']],np.float32),powers=np.asarray([v['power'] for v in config['targets']],np.float32))
    np.savez_compressed(stage/'trees.npz',**packed)
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


def load(stage):
    for name in ('legacy_gru','temporal_net','backbone','orderflow'):sys.modules.pop(name,None)
    sys.path.insert(0,str(stage))
    try:
        spec=importlib.util.spec_from_file_location('boost_stage_'+stage.name,stage/'solution.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.PredictionModel()
    finally:sys.path.pop(0)
