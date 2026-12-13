"""Change only exported candidate kernels; preserve public9 reference sources."""
from pathlib import Path
import ast,shutil


def optimize(stage,include_recurrent=True):
    changed=[]
    names=['solution.py','parent15.py','backbone.py','legacy_gru.py','temporal_net.py','fast_readout.py']+(['spectral_net.py'] if include_recurrent else [])
    for name in names:
        path=stage/name;source=path.read_text();tree=ast.parse(source)
        protected=[]
        if name=='legacy_gru.py' and not include_recurrent:protected=[(n.lineno,n.end_lineno) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='gru']
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='np' and node.func.attr=='dot':
                assert len(node.args)==3 and not node.keywords,(name,node.lineno)
        lines=source.splitlines();count=0
        for i,line in enumerate(lines):
            if any(a<=i+1<=b for a,b in protected):continue
            count+=line.count('np.dot(');lines[i]=line.replace('np.dot(','matvec(')
        source='\n'.join(lines)+'\n'
        if name!='legacy_gru.py' or include_recurrent:source=source.replace('np.asfortranarray','np.ascontiguousarray')
        else:
            anchor='        self.h0=np.zeros';assert anchor in source
            source=source.replace(anchor,'        packed=list(self.weights)\n        for i in (6,8,9,10,12,14):packed[i]=np.ascontiguousarray(packed[i])\n        self.weights=tuple(packed)\n'+anchor,1)
        if name=='legacy_gru.py' and include_recurrent:
            assert '@njit\ndef gru' in source
            source=source.replace('@njit\ndef gru',"@njit(fastmath={'contract','reassoc'})\ndef gru",1)
        if count:
            lines=source.splitlines();index=next(i for i,line in enumerate(lines) if line.startswith('from numba import '));lines.insert(index+1,'from native_math import matvec');source='\n'.join(lines)+'\n'
        ast.parse(source,feature_version=(3,11));path.write_text(source);changed.append(dict(file=name,small_matvec_calls=count))
    shutil.copy2(Path(__file__).with_name('native_math.py'),stage/'native_math.py')
    return ['native_math.py'],dict(files=changed,learned_weights_unchanged=True,gru_and_spectral_matrix_products_vectorized=include_recurrent,spectral_complex_recurrence_unchanged=True,matrix_layout='C for direct row products',math_flags=['contract','reassoc'])
