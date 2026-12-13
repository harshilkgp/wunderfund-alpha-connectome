"""Evaluate the same selected polynomial as one small matrix product."""
from common import *
import shutil, ast
from submission35.helpers.activations import Activations

stage = ROOT / 'submission41'
history = RUN / 'quadratic_before_vectorization'
history.mkdir(exist_ok=True)
for name in ('solution.py', 'parent14.py', 'spectral_net.py', 'neural_weights.npz'):
    if not (history / name).exists():
        shutil.copy2(stage / name, history / name)
for name in ('41_runtime.json', '41_stream_verification.json', '41_runtime_manifest.json'):
    if not (history / name).exists():
        shutil.copy2(RUN / name, history / name)
with np.load(stage / 'neural_weights.npz') as z:
    w = {k: z[k] for k in z.files}
if 'quad_coef' not in w:
    w['quad_coef'] = np.ascontiguousarray(np.column_stack((w['quad_linear'], w['quad_diagonal'], w['quad_interaction'])), np.float32)
    np.savez_compressed(stage / 'neural_weights.npz', **w)
    source = (stage / 'solution.py').read_text()
    source = source.replace("'quad_bias','quad_blend')", "'quad_bias','quad_blend','quad_coef')")
    source = source.replace('quad_bias,quad_blend=weights', 'quad_bias,quad_blend,quad_coef=weights')
    source = source.replace('z,h,joint,delta,skip=state', 'z,h,joint,delta,skip,qjoint,qdelta=state')
    source = source.replace('(928,64,128,2,2)', '(928,64,128,2,2,384,2)')
    begin = source.index('    for k in range(2):\n        correction=quad_bias[k]')
    end = source.index('\n\n_CLASSES={}', begin)
    source = source[:begin] + '''    qjoint[:128]=joint
    for j in range(quad_pairs.shape[1]):
        qjoint[128+j]=h[np.int32(quad_pairs[0,j])]*h[np.int32(quad_pairs[1,j])]
    np.dot(quad_coef,qjoint,qdelta)
    for k in range(2):
        result[k]+=quad_blend[k]*(qdelta[k]+quad_bias[k])

''' + source[end:]
    ast.parse(source, feature_version=(3, 11))
    (stage / 'solution.py').write_text(source, encoding='utf-8')
    for name in ('parent14.py', 'spectral_net.py'):
        path = stage / name
        tree = Activations().visit(ast.parse(path.read_text()))
        source = 'from fast_activations import fast_sigmoid, fast_tanh\n' + ast.unparse(ast.fix_missing_locations(tree)) + '\n'
        ast.parse(source, feature_version=(3, 11))
        path.write_text(source, encoding='utf-8')
with np.load(history / 'neural_weights.npz') as previous:
    for name in previous.files:
        np.testing.assert_array_equal(previous[name], w[name])
manifest_path = RUN / '41_runtime_manifest.json'
manifest = json.loads(manifest_path.read_text())
manifest['hashes'] = {name: hashlib.sha256((stage / name).read_bytes()).hexdigest() for name in manifest['files']}
write(manifest_path, manifest)
path = stage / 'MODEL.json'
metadata = json.loads(path.read_text())
metadata['runtime_quadratic_implementation'] = dict(same_learned_coefficients=True,
    polynomial='Concatenate linear, diagonal and256interaction coefficients; compute256products once and one2x384matrix product',
    additional_activation_lookups='Use existing cubic Hermite tanh/sigmoid tables in parent14 and the slow spectral branch',
    activation_approximation=True, original_measurements='runs/v38_42_batch/quadratic_before_vectorization/',
    verification_required='Repeat80kfull-context independent streaming and unchanged runtime screen')
write(path, metadata)
event('quadratic_evaluation_optimized', learned_coefficients_unchanged=True, activation_approximation=True)
