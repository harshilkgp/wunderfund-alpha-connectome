"""Check weight replacement on one fitting sequence before final selection."""
from core import *
from submission28.helpers.bundle import export,load
from submission28.helpers.evaluate import candidates,predict,arrays
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import psutil


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([0 if 0 in p.cpu_affinity() else p.cpu_affinity()[0]])
    config=dict(name='readout_epoch1_weight0.5',mode='readout',epoch=1,factor=.5)
    stage=RUN/'export_probe';export(config,stage);native=load(stage,'probe28')
    record=json.loads((RUN/'cache_plan.json').read_text())['records'][0]
    with np.load(CACHE/f"{record['source']}_{record['group']:05d}.npz") as z:d={k:z[k] for k in z.files}
    expected=predict(candidates()[config['name']],d,arrays())
    x,y,m=Reader(record['source']).read(record['group']);actual=np.empty_like(expected);position=0
    torch.set_flush_denormal(False)
    for j,row in enumerate(x):
        pred=native.predict(SimpleNamespace(seq_ix=280701,step_in_seq=j,need_prediction=j>=99,state=row))
        if position<len(d['rows']) and j==d['rows'][position]:actual[position]=pred;position+=1
    error=abs(actual-expected);assert np.isfinite(actual).all()
    assert np.any(error>3e-4,axis=1).mean()<.005,float(error.max())
    report=dict(source=record['source'],group=record['group'],streaming_rows=len(x),comparison_rows=len(actual),
                max_error=float(error.max()),not_a_selection_score=True,frozen_weights_checked=True)
    (RUN/'export_probe.json').write_text(json.dumps(report,indent=2));event('memory_adapt_export_probe',**report)


if __name__=='__main__':main()
