"""Check the delivered archive independently of project helper modules."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zipfile
import numpy as np
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[2]
archive_path=root/'submission.zip'
with zipfile.ZipFile(archive_path) as archive:
    metadata=json.loads(archive.read('MODEL.json'))
run=root/'runs'/('refinement_v3' if 'candidate' in metadata else 'temporal_readout')
with tempfile.TemporaryDirectory(prefix='zip_check_',dir=run) as folder:
    folder=Path(folder).resolve()
    assert folder.is_relative_to(run.resolve())
    with zipfile.ZipFile(archive_path) as archive:
        names=archive.namelist()
        required={'solution.py','model.onnx','MODEL.json','verification.json'}
        assert required.issubset(names) and set(names).issubset(required|{'projection.npy'})
        assert archive.testzip() is None
        archive.extractall(folder)
    ast.parse((folder/'solution.py').read_text(),feature_version=(3,11))
    spec=importlib.util.spec_from_file_location('isolated_submission',folder/'solution.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.PredictionModel()
    pf=pq.ParquetFile(root/'datasets/valid.parquet')
    table=pf.read_row_group(0)
    features=table.column_names[4:-2]
    assert len(features)==112
    x=np.column_stack([table[name].to_numpy() for name in features]).astype(np.float32)
    seq=int(table['seq_ix'][0].as_py())
    for step in range(1000):
        value=model.predict(SimpleNamespace(seq_ix=seq,step_in_seq=step,
                                            need_prediction=step>=99,state=x[step]))
        if step<99:
            assert value is None
        else:
            assert value.shape==(2,) and value.dtype==np.float32 and np.isfinite(value).all()
report={'archive':str(archive_path),'sha256':hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        'bytes':archive_path.stat().st_size,'files':names,'isolated_extraction_check':'passed',
        'python_3_11_syntax':'passed','rows_checked':1000}
(run/'archive_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
