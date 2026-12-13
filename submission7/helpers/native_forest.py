"""Compile the supplied C decisions locally, then call them without Python dispatch."""
from pathlib import Path
import ctypes,hashlib,os,shutil,subprocess
import numpy as np
from numba import njit

_compiler=shutil.which('cc') or shutil.which('gcc')
if _compiler is None:raise RuntimeError('The competition build-essential C compiler is required')
_source=Path(__file__).with_name('forest.c')
_digest=hashlib.sha256(_source.read_bytes()).hexdigest()[:16]
_directory=Path(os.environ.get('NUMBA_CACHE_DIR',str(Path(__file__).parent/'__pycache__')))/('connectome7_'+_digest)
_directory.mkdir(parents=True,exist_ok=True)
_library_path=_directory/('forest.dll' if os.name=='nt' else 'forest.so')
_command=[_compiler,'-O3','-std=c99','-shared','-ffp-contract=off']
_command+=['-static-libgcc'] if os.name=='nt' else ['-fPIC']
_temporary=_library_path.with_name(f'forest_{os.getpid()}'+_library_path.suffix)
_command+=['-o',str(_temporary),str(_source)]
if not _library_path.exists():
    _env=os.environ.copy()
    for _key in ('TEMP','TMP','TMPDIR'):_env[_key]=str(_directory)
    _built=subprocess.run(_command,capture_output=True,timeout=180,env=_env)
    if _built.returncode:raise RuntimeError('C model compilation failed: '+_built.stderr.decode(errors='replace'))
    os.replace(_temporary,_library_path)
_library=ctypes.CDLL(str(_library_path))
_predict=_library.predict_forest
_predict.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_double)]
_predict.restype=None


@njit
def forest_values(g):
    out=np.empty(2,np.float64)
    _predict(g.ctypes,out.ctypes)
    return out
