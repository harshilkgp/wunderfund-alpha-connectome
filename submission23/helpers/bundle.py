"""Export native tree arrays, preserving every scored-parent weight."""
from pathlib import Path
import sys,shutil,ast,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission23.helpers.core import *
from submission22.helpers.core import Head as DummyHead
from submission21.helpers.bundle import export as export_parent,load


def export(state,config,stage):
    dummy=DummyHead(rank=0)
    files=export_parent(dummy,dict(family='linear',blends=[0.,0.]),stage)
    files.remove('quadratic_weights.npz')
    mean=state['mean'].numpy().astype(np.float64);std=state['std'].numpy().astype(np.float64);coef=state['coef'].numpy().astype(np.float64)
    rawcoef=coef[:,:DIM]/std
    model=TreeHead().load_state_dict(state);arrays={k:[] for k in ('targets','features','thresholds','leaves')}
    def heap(node):
        features=np.zeros(15,np.int16);thresholds=np.zeros(15,np.int16);leaves=np.zeros(16,np.float64)
        def add(n,i,depth):
            if depth==4:
                assert 'leaf_value' in n;leaves[i-15]=float(n['leaf_value']);return
            if 'leaf_value' in n:add(n,2*i+1,depth+1);add(n,2*i+2,depth+1)
            else:
                assert n['decision_type']=='<='
                features[i]=int(n['split_feature']);threshold=int(np.floor(float(n['threshold'])*128))
                assert -32768<=threshold<=32767;thresholds[i]=threshold
                add(n['left_child'],2*i+1,depth+1);add(n['right_child'],2*i+2,depth+1)
        add(node,0,0);return features,thresholds,leaves
    for k,booster in enumerate(model.models):
        if not config['blends'][k]:continue
        for tree in booster.dump_model(num_iteration=model.trees)['tree_info']:
            features,thresholds,leaves=heap(tree['tree_structure']);arrays['targets'].append(k)
            arrays['features'].append(features);arrays['thresholds'].append(thresholds);arrays['leaves'].append(leaves)
    original=np.asarray(arrays['features'],np.int16);used=np.unique(original)
    arrays['features']=np.searchsorted(used,original).astype(np.int16)
    weights={k:np.asarray(v,np.float64 if k=='leaves' else np.int32 if k=='targets' else np.int16) for k,v in arrays.items()}
    weights.update(low=(mean-8*std).astype(np.float32),high=(mean+8*std).astype(np.float32),linear=rawcoef.astype(np.float32),
                   bias=(coef[:,DIM]-rawcoef@mean).astype(np.float32),alpha=np.asarray(config['blends'],np.float32),
                   used=used.astype(np.int32),mean=mean[used].astype(np.float32),std=std[used].astype(np.float32))
    np.savez_compressed(stage/'tree_weights.npz',**weights)
    # The scored parent archive still computes a spectral scalar forecast that
    # has no consumer in public14 or this residual. Use the feature-only kernel
    # and its previously implemented fixed-eight-mode SIMD recurrence. This
    # keeps every learned weight and the same causal state equations.
    spectral=(ROOT/'submission14/helpers/spectral_features.py').read_text()
    assert 'class FeatureState:' in spectral
    (stage/'spectral_net.py').write_text(spectral+'\n\nPredictionModel=FeatureState\n')
    # Inline the small parent call graph into the fused streaming kernel.
    # This removes repeated argument/reference bookkeeping without changing
    # arithmetic or trained parameters. The SIMD spectral function stays out
    # of line to preserve its explicit compiler flags.
    for name in ('legacy_gru.py','temporal_net.py','backbone.py','parent14.py'):
        path=stage/name;text=path.read_text();path.write_text(text.replace('@njit\n',"@njit(inline='always')\n"))
    # Python lowers very long positional calls to CALL_FUNCTION_EX, which
    # Numba's IR inliner cannot process. Group the existing arguments into
    # state/weight tuples and unpack them inside the same function body.
    for name,prefix,count in (('temporal_net.py',2,8),('legacy_gru.py',1,15),('spectral_net.py',2,12)):
        path=stage/name;text=path.read_text();tree=ast.parse(text)
        original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='advance')
        fused=copy.deepcopy(original);fused.name='fused_advance';args=[a.arg for a in original.args.args]
        fused.args.args=fused.args.args[:prefix]+[ast.arg(arg='state'),ast.arg(arg='weights')]
        assignments=ast.parse(','.join(args[prefix:prefix+count])+'=state\n'+','.join(args[prefix+count:])+'=weights\n').body
        fused.body=assignments+fused.body
        path.write_text(text+'\n\n'+ast.unparse(ast.fix_missing_locations(fused))+'\n')
    shutil.copy2(ROOT/'submission23/helpers/runtime.py',stage/'solution.py');files+=['tree_weights.npz']
    for name in files:
        if name.endswith('.py'):ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files
