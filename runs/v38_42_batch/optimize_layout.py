"""Retain coefficients and frozen choices; use measured faster buffer layouts."""
from common import *
import shutil, ast

history = RUN / 'initial_runtime'
history.mkdir(exist_ok=True)
for family in ('39', '40', '41'):
    stage = ROOT / ('submission' + family)
    for suffix in ('runtime.json', 'stream_verification.json', 'runtime_manifest.json'):
        path = RUN / f'{family}_{suffix}'
        backup = history / path.name
        if not backup.exists():
            shutil.copy2(path, backup)
    files = ('solution.py', 'parent23.py', 'parent14.py')
    original_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.glob('*.npz')}
    for name in files:
        backup = history / (family + '_' + name)
        if not backup.exists():
            shutil.copy2(stage / name, backup)
        source = (stage / name).read_text()
        if name == 'solution.py':
            source = source.replace('for i in (4,6):weights[i]=np.asfortranarray(weights[i])',
                                    'for i in (4,6):weights[i]=np.ascontiguousarray(weights[i])')
            if not source.startswith('import os\n'):
                source = "import os\nfor key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'\n" + source
        elif name == 'parent23.py':
            source = source.replace('weights[2]=np.asfortranarray(weights[2])', 'weights[2]=np.ascontiguousarray(weights[2])')
        else:
            source = source.replace('for i in (0,2,4,5,7,9):', 'for i in (0,4,5,7):')
        ast.parse(source, feature_version=(3, 11))
        (stage / name).write_text(source, encoding='utf-8')
    assert original_hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.glob('*.npz')}
    path = RUN / f'{family}_runtime_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['hashes'] = {n: hashlib.sha256((stage / n).read_bytes()).hexdigest() for n in manifest['files']}
    write(path, manifest)
    path = stage / 'MODEL.json'
    metadata = json.loads(path.read_text())
    metadata['runtime_layout_optimization'] = dict(coefficient_npz_hashes_unchanged=original_hashes,
        changes='C storage for neural output/skip, parent tree linear, and parent14 memory/skip; thread environment set before NumPy import',
        reason='Initial conservative runtime screen failed; repeat independent streaming and timing before packaging',
        original_measurements='runs/v38_42_batch/initial_runtime/')
    write(path, metadata)
    event('layout_optimized', candidate='submission' + family, learned_coefficients_unchanged=True)
