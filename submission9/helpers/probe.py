"""Check exact initialization, readout decomposition and CPU BPTT throughput."""
from core import *
import json,time
from threadpoolctl import threadpool_limits
from submission2.helpers.improve_model import read_group
from submission8.legacy_gru import PredictionModel
import pyarrow.parquet as pq
from types import SimpleNamespace


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    limits = threadpool_limits(limits=1)
    torch.manual_seed(82110)
    model = RecurrentModel()
    p = pq.ParquetFile(ROOT/'datasets/valid.parquet')
    _,seq,need,x,y = read_group(p,0)
    session = baseline_encoder()
    started = time.perf_counter()
    lower,reference = encode(session,x)
    enc_s = time.perf_counter()-started
    started = time.perf_counter()
    fixed = fixed_features(x)
    fixed_s = time.perf_counter()-started
    with torch.no_grad():
        hidden,_ = model.upper(torch.from_numpy(lower[None]))
        predicted = model.readout(hidden,torch.from_numpy(fixed[None])).numpy()[0]
    hidden_error = float(np.max(abs(hidden.numpy()[0]-reference)))
    print(json.dumps(dict(event='hidden_initialization',max_error=hidden_error,
                mean_error=float(np.mean(abs(hidden.numpy()[0]-reference))))),flush=True)
    assert hidden_error < 2e-4
    raw = source_weights()
    raw['powers'] = np.ones(2,np.float32)
    raw['scales'] = np.ones(2,np.float32)
    path = RUN/'probe_weights.npz'
    np.savez(path,**raw)
    stream = PredictionModel(path)
    actual = []
    for i,row in enumerate(x):
        pp = stream.predict(SimpleNamespace(seq_ix=seq,step_in_seq=i,
                              need_prediction=bool(need[i]),state=row))
        if pp is not None:
            actual.append(pp)
    error = float(np.max(abs(np.array(actual)-predicted[need])))
    assert error < 1e-4,error
    online = upper_session()
    hh = online.run(['hidden'],{'lower':lower[:,None],
                       'initial':np.zeros((1,1,128),np.float32)})[0][:,0,0]
    ort_error = float(np.max(abs(hh-reference)))
    assert ort_error < 1e-5,ort_error
    print(json.dumps(dict(event='exact_baseline',readout_max_error=error,
                          hidden_max_error=float(np.max(abs(hidden.numpy()[0]-reference))),
                          ort_error=ort_error,encoder_seconds=enc_s,
                          frozen_features_seconds=fixed_s)),flush=True)
    results=[]
    for threads,batch in ((1,16),(2,16),(2,32),(4,32)):
        torch.set_num_threads(threads)
        xx = torch.from_numpy(np.tile(lower[1000:1000+WARM+STEPS][None],(batch,1,1)))
        ff = torch.from_numpy(np.tile(fixed[1000+WARM:1000+WARM+STEPS][None],(batch,1,1)))
        yy = torch.from_numpy(np.tile(np.clip(y[1000+WARM:1000+WARM+STEPS],-2,2)[None],(batch,1,1)))
        initial = torch.from_numpy(np.tile(reference[999][None,None],(1,batch,1)))
        optimizer=torch.optim.AdamW(model.upper.parameters(),lr=1e-5,weight_decay=1e-4)
        times=[]
        for j in range(4):
            start=time.perf_counter()
            with torch.no_grad():
                _,h = model.upper(xx[:,:WARM],initial)
            predicted,h = model(xx[:,WARM:],h.detach(),ff)
            loss=(yy.abs()*(predicted-yy).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.upper.parameters(),1.)
            optimizer.step()
            times.append(time.perf_counter()-start)
        result=dict(threads=threads,batch=batch,seconds=float(np.median(times[1:])),
                    two_pass_minutes=float(np.median(times[1:]))*10748/batch*2/60)
        results.append(result)
        print(json.dumps(result),flush=True)
    (RUN/'probe.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
