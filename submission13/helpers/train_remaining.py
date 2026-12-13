"""Fit remaining independent heads concurrently, sharing immutable binned data."""
from common import *
from objective import make_objective,gradient
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor,as_completed
from queue import Queue


def main():
    threadpool_limits(limits=1,user_api='blas');assert (RUN/'mse_t0_complete.json').exists()
    parameters=dict(metric='None',learning_rate=.03,num_leaves=31,max_depth=6,min_data_in_leaf=200,lambda_l2=25.,
      feature_fraction=.8,bagging_fraction=.85,bagging_freq=1,max_bin=63,bin_construct_sample_cnt=50000,
      num_threads=3,verbosity=-1,seed=132203,deterministic=True,force_col_wise=True,feature_pre_filter=False)
    tasks=[(name,k) for name in ('mse','correlation') for k in range(2) if not (RUN/f'{name}_t{k}_complete.json').exists()]
    if tasks:
        event('train','boost_shared_dataset_loading',pending=tasks)
        full=lgb.Dataset(str(RUN/'train.bin'),params=parameters,free_raw_data=True);full.construct()
        indices=np.load(RUN/'fit_row_indices.npy');assert len(indices)==322048
        y=np.array(np.load(OLD/'train_cache/y.npy',mmap_mode='r')[indices],dtype=np.float64)
        base=np.array(np.load(OLD/'train_cache/base.npy',mmap_mode='r')[indices],dtype=np.float64)
        source=np.array(np.load(OLD/'train_cache/weight.npy',mmap_mode='r')[indices],dtype=np.float64)
        source[:81920]=.25;source[81920:]=.25+.75*(source[81920:]>.5)
        slots=Queue();workers=min(3,len(tasks))
        # Construct handles serially, then each worker exclusively owns one
        # mutable subset handle. Only the immutable reference bins are shared.
        for _ in range(workers):
            ds=full.subset(indices.tolist(),params=parameters);ds.construct();slots.put(ds)
        def fit(task):
            name,k=task;ds=slots.get();channel=f'train_{name}_t{k}';path=RUN/f'{name}_t{k}.txt';temporary=path.with_suffix('.tmp.txt')
            try:
                yy=np.ascontiguousarray(y[:,k]);bb=np.ascontiguousarray(base[:,k]);weight=np.ascontiguousarray(source*abs(yy))
                ds.set_label(yy);ds.set_weight(weight);ds.set_init_score(bb)
                cfg=parameters.copy();cfg['objective']='regression' if name=='mse' else make_objective(yy,weight)
                start=time.perf_counter();event(channel,'boost_fit_starting',objective=name,target=k,initial_correlation=float(gradient(bb,yy,weight)[4]))
                def callback(env):
                    if (env.iteration+1)%32==0:
                        env.model.save_model(str(temporary));os.replace(temporary,path)
                        event(channel,'boost_training',objective=name,target=k,trees=env.iteration+1,total=256,seconds=round(time.perf_counter()-start,1))
                callback.order=20;booster=lgb.train(cfg,ds,num_boost_round=256,callbacks=[callback]);booster.save_model(str(temporary));os.replace(temporary,path)
                record=dict(objective=name,target=k,trees=booster.num_trees(),seconds=time.perf_counter()-start,features=DIM,rows=len(y),
                  original_sequences=640,valid_fit_sequences=469,source_weights='0.25original;0.25+0.75mask validation fit',
                  row_sampling='Every fourth sorted seeded cached sample within every fitting sequence; original128rows/group,validfit512rows/group;322048total',
                  base='Frozen public9 GRU/CNN calibrated forecast as per-row initial score; inference adds correction only',
                  scoring_mask_is_input=False,num_training_threads=3,
                  gradient='Exact gradient of negative globally pooled clipped weighted Pearson; positive curvature approximation' if name=='correlation' else 'Weighted MSE control')
                (RUN/f'{name}_t{k}_complete.json').write_text(json.dumps(record,indent=2));event(channel,'boost_head_complete',**record);return record
            finally:slots.put(ds)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(fit,task) for task in tasks]
            for future in as_completed(futures):future.result()
    records=[json.loads((RUN/f'{name}_t{k}_complete.json').read_text()) for name in ('mse','correlation') for k in range(2)]
    assert all(d['rows']==322048 and d['trees']==256 for d in records)
    (RUN/'training_complete.json').write_text(json.dumps(dict(models=records,features=DIM,fingerprint=fingerprint()),indent=2));event('train','boost_training_complete',models=len(records))


if __name__=='__main__':main()
