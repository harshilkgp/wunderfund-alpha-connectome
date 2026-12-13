"""Reuse the existing project activation approximation without changing it."""
from pathlib import Path
import ast,shutil,hashlib
ROOT=Path(__file__).resolve().parents[2]


class Activations(ast.NodeTransformer):
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='np' and node.func.attr=='tanh':node.func=ast.Name(id='fast_tanh',ctx=ast.Load())
        return node
    def visit_BinOp(self,node):
        self.generic_visit(node)
        if not isinstance(node.op,ast.Div) or not isinstance(node.right,ast.BinOp):return node
        rhs=node.right
        if not isinstance(rhs.op,ast.Add) or not isinstance(rhs.right,ast.Call):return node
        call=rhs.right
        if not (isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=='np' and call.func.attr=='exp'):return node
        if not (len(call.args)==1 and isinstance(call.args[0],ast.UnaryOp) and isinstance(call.args[0].op,ast.USub)):return node
        def unit(n):return (isinstance(n,ast.Constant) and n.value==1) or (isinstance(n,ast.Call) and len(n.args)==1 and isinstance(n.args[0],ast.Constant) and n.args[0].value==1)
        if unit(node.left) and unit(rhs.left):return ast.copy_location(ast.Call(func=ast.Name(id='fast_sigmoid',ctx=ast.Load()),args=[call.args[0].operand],keywords=[]),node)
        return node


def optimize(stage):
    for name in ('legacy_gru.py','temporal_net.py'):
        p=stage/name;tree=Activations().visit(ast.parse(p.read_text()))
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in ('gru','advance','fused_advance'):
                for dec in node.decorator_list:
                    if isinstance(dec,ast.Call) and isinstance(dec.func,ast.Name) and dec.func.id=='njit':dec.keywords.append(ast.keyword(arg='fastmath',value=ast.Set(elts=[ast.Constant(value='contract'),ast.Constant(value='reassoc')])))
        text='from fast_activations import fast_sigmoid, fast_tanh\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n';ast.parse(text,feature_version=(3,11));p.write_text(text)
    source=ROOT/'submission20/fast_activations.py';shutil.copy2(source,stage/'fast_activations.py')
    assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256((stage/'fast_activations.py').read_bytes()).digest()
