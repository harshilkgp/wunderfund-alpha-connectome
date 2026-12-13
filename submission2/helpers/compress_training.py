"""Safely checkpoint/restart our own fit with a train-only feature projection."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
from pathlib import Path
import shutil
import numpy as np
import psutil
from submission2.helpers.improve_model import ROOT,RUN,save_stats,solve


def compress(pid):
    parent=psutil.Process(pid)
    command=parent.cmdline()
    if Path(parent.cwd()).resolve()!=ROOT or 'fit' not in command or not any(
            Path(s).name=='improve_model.py' for s in command):
        raise RuntimeError('Refusing to interrupt an unrelated process')
    targets=parent.children(recursive=True)+[parent]
    print(json.dumps({'checkpoint_restart_pids':[p.pid for p in targets]}),flush=True)
    for process in targets:
        process.terminate()
    _,alive=psutil.wait_procs(targets,timeout=10)
    for process in alive:
        process.kill()
    path=RUN/'training_stats.npz'
    shutil.copy2(path,RUN/'full_feature_prefix_stats.npz')
    projection=np.load(RUN/'candidate_projection.npy').astype(np.float64)
    with np.load(path) as old:
        a,b,done,rows=old['a'],old['b'],old['groups'],int(old['rows'])
    assert a.shape[-1]==projection.shape[0]
    pa=np.asarray([projection.T@ak@projection for ak in a])
    pb=b@projection
    # Convert existing sufficient statistics exactly; no completed rows are lost.
    np.save(RUN/'projection.npy',projection.astype(np.float32))
    save_stats(path,pa,pb,set(done.tolist()),rows)
    solve()
    print(json.dumps({'preserved_sequences':len(done),'preserved_training_rows':rows,
                      'fitted_dimension':projection.shape[1]}),flush=True)
