"""Portable depth-six integer tree heaps and optional fast neural activations."""
from core import *
import ast
import shutil
import zipfile


class Activations(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'np' and node.func.attr == 'tanh'):
            node.func = ast.Name(id='fast_tanh', ctx=ast.Load())
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if not isinstance(node.op, ast.Div) or not isinstance(node.right, ast.BinOp):
            return node
        rhs = node.right
        if not isinstance(rhs.op, ast.Add) or not isinstance(rhs.right, ast.Call):
            return node
        call = rhs.right
        if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                and call.func.value.id == 'np' and call.func.attr == 'exp'):
            return node
        if not (len(call.args) == 1 and isinstance(call.args[0], ast.UnaryOp)
                and isinstance(call.args[0].op, ast.USub)):
            return node
        # Only unit-numerator/unit-offset sigmoid expressions occur here.
        def unit(n):
            return ((isinstance(n, ast.Constant) and n.value == 1) or
                    (isinstance(n, ast.Call) and len(n.args)==1 and isinstance(n.args[0],ast.Constant)
                     and n.args[0].value==1))
        if not (unit(node.left) and unit(rhs.left)):
            return node
        return ast.copy_location(ast.Call(func=ast.Name(id='fast_sigmoid',ctx=ast.Load()),
                                         args=[call.args[0].operand],keywords=[]),node)


def optimize_activations(stage):
    for name in ('legacy_gru.py','temporal_net.py'):
        path=stage/name
        source=path.read_text()
        tree=Activations().visit(ast.parse(source))
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in ('gru','advance','fused_advance'):
                for dec in node.decorator_list:
                    if isinstance(dec,ast.Call) and isinstance(dec.func,ast.Name) and dec.func.id=='njit':
                        dec.keywords.append(ast.keyword(arg='fastmath',value=ast.Set(elts=[ast.Constant(value='contract'),ast.Constant(value='reassoc')])))
        source='from fast_activations import fast_sigmoid, fast_tanh\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
        ast.parse(source,feature_version=(3,11))
        path.write_text(source)
    shutil.copy2(ROOT/'submission20/fast_activations.py',stage/'fast_activations.py')


def copy_parent(stage, fast=True):
    stage.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ROOT/'submission7.zip') as z:
        files=[n for n in z.namelist() if n.endswith(('.py','.npz'))]
        for name in files:
            (stage/name).write_bytes(z.read(name))
    if fast:
        optimize_activations(stage)
        files.append('fast_activations.py')
    return files


def export(config, stage):
    files=copy_parent(stage)
    mean,std,coef=fixed()
    models=models_for(config)
    target_families=config.get('target_families',[config['family']]*2)
    depth_limit=4 if all(f=='scored' for f in target_families) else 6
    inner=2**depth_limit-1
    fields={k:[] for k in ('targets','features','thresholds','leaves')}
    def heap(node):
        features=np.zeros(inner,np.int16)
        thresholds=np.zeros(inner,np.int16)
        leaves=np.zeros(inner+1,np.float64)
        def add(n,i,depth):
            if depth==depth_limit:
                assert 'leaf_value' in n
                leaves[i-inner]=float(n['leaf_value'])
            elif 'leaf_value' in n:
                add(n,2*i+1,depth+1)
                add(n,2*i+2,depth+1)
            else:
                assert n['decision_type']=='<='
                features[i]=int(n['split_feature'])
                thresholds[i]=int(np.floor(float(n['threshold'])*128))
                add(n['left_child'],2*i+1,depth+1)
                add(n['right_child'],2*i+2,depth+1)
        add(node,0,0)
        return features,thresholds,leaves
    for k,model in enumerate(models):
        if config['blends'][k]==0:
            continue
        for tree in model.dump_model(num_iteration=config['trees'][k])['tree_info']:
            f,t,v=heap(tree['tree_structure'])
            fields['targets'].append(k)
            fields['features'].append(f)
            fields['thresholds'].append(t)
            fields['leaves'].append(v)
    original=np.asarray(fields['features'],np.int16)
    interactions='interactions' in target_families
    used=np.arange(DIM+160,dtype=np.int32) if interactions else np.unique(original)
    fields['features']=np.searchsorted(used,original).astype(np.int16)
    weights={k:np.asarray(v,np.float64 if k=='leaves' else np.int32 if k=='targets' else np.int16)
             for k,v in fields.items()}
    m=mean.astype(np.float64)
    s=std.astype(np.float64)
    c=coef.astype(np.float64)
    rawcoef=c[:,:DIM]/s
    weights.update(low=(m-8*s).astype(np.float32),high=(m+8*s).astype(np.float32),
                   linear=rawcoef.astype(np.float32),bias=(c[:,DIM]-rawcoef@m).astype(np.float32),
                   alpha=np.asarray(config['blends'],np.float32),used=used.astype(np.int32),
                   mean=mean if interactions else mean[used],std=std if interactions else std[used])
    np.savez_compressed(stage/'tree_weights.npz',**weights)
    source=(ROOT/'submission23/solution.py').read_text()
    first=source.index('        # Complete depth-four heaps')
    last=source.index('        values[targets[t]]+=',first)
    source=source[:first]+f'''        node=0
        for depth in range({depth_limit}):
            node=2*node+1+np.int32(q[features[t,node]]>thresholds[t,node])
'''+source[last:]
    source=source.replace('leaves[t,node-15]',f'leaves[t,node-{inner}]')
    if interactions:
        source=source.replace('for j in range(len(used)):', 'for j in range(922):')
        point=source.index('    for t in range(len(targets)):')
        source=source[:point]+'    fill_extra(q)\n'+source[point:]
        source='from interactions_runtime import fill_extra\n'+source
        shutil.copy2(Path(__file__).with_name('interactions_runtime.py'),stage/'interactions_runtime.py')
        files.append('interactions_runtime.py')
    (stage/'solution.py').write_text(source)
    for name in files:
        if name.endswith('.py'):
            ast.parse((stage/name).read_text(),feature_version=(3,11))
    return files


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    if args.probe:
        stage=RUN/'activation_probe'
        copy_parent(stage)
        event('activation_probe_exported',stage=str(stage))
    else:
        config=json.loads((RUN/'frozen_selection.json').read_text())
        files=export(config,ROOT/'submission25')
        (RUN/'runtime_manifest.json').write_text(json.dumps(dict(files=files),indent=2))
        event('deep_forest_runtime_exported',files=files)
