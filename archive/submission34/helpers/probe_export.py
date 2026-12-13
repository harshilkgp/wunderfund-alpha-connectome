"""Check the selected-input native conversion before comparing selection scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission34.helpers.core import *
from submission34.helpers.bundle import export,load
from submission34.helpers.independent import Reference
from submission28.helpers.core import Reader
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import psutil


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    process=psutil.Process();process.cpu_affinity([0 if 0 in process.cpu_affinity() else process.cpu_affinity()[0]])
    path=RUN/'sparse64_epoch_1.pt';config=dict(name='sparse64_epoch1',mode='sparse64',epoch=1,blend=.25,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    stage=RUN/'export_probe';export(config,stage);native=load(stage,'probe34');reference=Reference(config)
    record=json.loads((ROOT/'runs/v28_memory_adapt/cache_plan.json').read_text())['records'][0]
    x,y,m=Reader(record['source']).read(record['group']);expected=reference.predict(x,y,m)
    with np.load(ROOT/f"runs/v28_memory_adapt/fit_sequences/{record['source']}_{record['group']:05d}.npz") as z:rows=z['rows']
    actual=np.empty((len(rows),2),np.float32);position=0;torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        pred=native.predict(SimpleNamespace(seq_ix=340701,step_in_seq=j,need_prediction=j>=99,state=row))
        if position<len(rows) and j==rows[position]:actual[position]=pred;position+=1
    error=abs(actual-expected[rows]);assert np.isfinite(actual).all();assert np.any(error>3e-4,axis=1).mean()<.005,float(error.max())
    report=dict(source=record['source'],group=record['group'],streaming_rows=len(x),comparison_rows=len(actual),max_error=float(error.max()),not_a_selection_score=True)
    (RUN/'export_probe.json').write_text(json.dumps(report,indent=2));event('target1_specialist_export_probe',**report)


if __name__=='__main__':main()
