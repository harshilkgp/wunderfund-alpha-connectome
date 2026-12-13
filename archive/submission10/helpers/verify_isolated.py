"""Run extracted submission in fresh Python -I, without workspace import paths."""
from pathlib import Path
import sys,json,importlib.util
from types import SimpleNamespace
import numpy as np


def main():
    folder=Path(sys.argv[1]).resolve();input_path=Path(sys.argv[2]).resolve();report_path=Path(sys.argv[3]).resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('isolated_submission',folder/'solution.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);model=module.PredictionModel()
    with np.load(input_path,allow_pickle=False) as z:x=z['x'];expected=z['expected']
    actual=np.zeros_like(expected)
    for j,row in enumerate(x):
        p=model.predict(SimpleNamespace(seq_ix=101,step_in_seq=j,need_prediction=j>=99,state=row))
        if j<99:assert p is None
        else:
            assert p.shape==(2,) and p.dtype==np.float32 and np.isfinite(p).all();actual[j]=p
    np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-5,rtol=2e-5)
    paths={}
    for name in ('legacy_gru','temporal_net','spectral_net','stacking','backbone','fused'):
        if name in sys.modules:
            path=Path(sys.modules[name].__file__).resolve();assert path.parent==folder,(name,str(path));paths[name]=path.name
    report=dict(rows=len(x),fresh_python_isolated_mode=bool(sys.flags.isolated),local_modules_loaded_from_extracted_zip=paths,
      warmup_none='passed',prediction_contract='passed',max_error=float(abs(actual[99:]-expected[99:]).max()),
      bit_exact=bool(np.array_equal(actual[99:],expected[99:])))
    assert report['fresh_python_isolated_mode'];report_path.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
