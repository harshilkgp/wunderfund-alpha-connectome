"""Check optimization against full reference matrices before using its cache."""
from core import *
from submission12.helpers.fast_features import cnn_features,fixed_features_at
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    reader=Reader('valid');norm=normalizer()
    with np.load(BASE/'legacy_weights.npz') as z:w={k:z[k] for k in z.files}
    results=[]
    for group in (0,101):
        x,_,_=reader.read(group);rows=np.sort(np.random.default_rng(120401+group).choice(np.arange(99,20000),2048,replace=False))
        start=time.perf_counter();a=features(x,norm);old_cnn=time.perf_counter()-start
        b=cnn_features(x,norm['mean'],norm['std']);err_cnn=float(abs(a-b).max());assert err_cnn<1e-5,err_cnn
        start=time.perf_counter();old=fixed_features(x)[rows];old_fixed=time.perf_counter()-start
        new=fixed_features_at(x,rows,w);err_fixed=float(abs(old-new).max());assert err_fixed<2e-5,err_fixed
        times=[]
        for _ in range(3):
            start=time.perf_counter();cnn_features(x,norm['mean'],norm['std']);ct=time.perf_counter()-start
            start=time.perf_counter();fixed_features_at(x,rows,w);ft=time.perf_counter()-start;times.append((ct,ft))
        record=dict(group=group,cnn_max_error=err_cnn,fixed_max_error=err_fixed,old_cnn_seconds=old_cnn,old_fixed_seconds=old_fixed,
          fast_cnn_seconds=float(np.median(times,axis=0)[0]),fast_fixed_seconds=float(np.median(times,axis=0)[1]))
        results.append(record);print(json.dumps(record),flush=True)
    (RUN/'speed_probe.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
