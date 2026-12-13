"""Weighted-MSE and metric-gradient boosters over shared causal features."""
from common import *
from objective import make_objective,gradient
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import gc


class DiskFeatures(lgb.Sequence):
    batch_size=4096
    def __init__(self):
        self.latent=np.load(OLD/'train_cache/x.npy',mmap_mode='r');self.extra=np.load(RUN/'train_orderflow.npy',mmap_mode='r')
    def __len__(self):return len(self.latent)
    def __getitem__(self,key):
        if isinstance(key,slice):return np.column_stack((self.latent[key],self.extra[key])).astype(np.float32)
        return np.concatenate((self.latent[int(key)],self.extra[int(key)])).astype(np.float64)
    def close(self):self.latent._mmap.close();self.extra._mmap.close()


def main():
    threadpool_limits(limits=1,user_api='blas')
    assert (RUN/'objective_probe.json').exists()
    assert json.loads((RUN/'train_progress.json').read_text())['groups']==len(plan()['records'])
    params=dict(metric='None',learning_rate=.03,num_leaves=31,max_depth=6,min_data_in_leaf=200,lambda_l2=25.,
      feature_fraction=.8,bagging_fraction=.85,bagging_freq=1,max_bin=63,bin_construct_sample_cnt=50000,
      num_threads=4,verbosity=-1,seed=132203,deterministic=True,force_col_wise=True,feature_pre_filter=False)
    binary=RUN/'train.bin'
    if not binary.exists():
        event('train','boost_binning',features=DIM,rows=plan()['rows']);source=DiskFeatures()
        ds=lgb.Dataset(source,label=np.zeros(len(source)),params=params,free_raw_data=True);ds.construct();ds.save_binary(str(binary));del ds;source.close();del source;gc.collect()
    full=lgb.Dataset(str(binary),params=params,free_raw_data=True);full.construct()
    indices=np.arange(0,plan()['rows'],4,dtype=np.int32);np.save(RUN/'fit_row_indices.npy',indices)
    ds=full.subset(indices.tolist(),params=params);ds.construct()
    y=np.array(np.load(OLD/'train_cache/y.npy',mmap_mode='r')[indices],dtype=np.float64)
    base=np.array(np.load(OLD/'train_cache/base.npy',mmap_mode='r')[indices],dtype=np.float64)
    source=np.array(np.load(OLD/'train_cache/weight.npy',mmap_mode='r')[indices],dtype=np.float64)
    original_end=81920;source[:original_end]=.25;source[original_end:]=.25+.75*(source[original_end:]>.5)
    records=[]
    for objective in ('mse','correlation'):
        for k in range(2):
            filename=RUN/f'{objective}_t{k}.txt';completion=RUN/f'{objective}_t{k}_complete.json'
            if completion.exists():
                record=json.loads(completion.read_text());assert record['rows']==len(y);records.append(record);continue
            weight=np.ascontiguousarray(source*abs(y[:,k]));yy=np.ascontiguousarray(y[:,k]);bb=np.ascontiguousarray(base[:,k])
            ds.set_label(yy);ds.set_weight(weight);ds.set_init_score(bb)
            cfg=params.copy();cfg['objective']='regression' if objective=='mse' else make_objective(yy,weight)
            start=time.perf_counter();initial_rho=float(gradient(bb,yy,weight)[4]);event('train','boost_fit_starting',objective=objective,target=k,initial_correlation=initial_rho)
            def callback(env):
                if (env.iteration+1)%32==0:
                    env.model.save_model(str(filename));event('train','boost_training',objective=objective,target=k,trees=env.iteration+1,total=256,seconds=round(time.perf_counter()-start,1))
            callback.order=20
            booster=lgb.train(cfg,ds,num_boost_round=256,callbacks=[callback]);booster.save_model(str(filename))
            rec=dict(objective=objective,target=k,trees=booster.num_trees(),seconds=time.perf_counter()-start,features=DIM,rows=len(y),
              original_sequences=640,valid_fit_sequences=469,source_weights='0.25original;0.25+0.75mask validation fit',
              row_sampling='Every fourth sorted seeded cached sample within every fitting sequence; original128rows/group,validfit512rows/group;322048total',
              base='Frozen public9 GRU/CNN calibrated forecast as per-row initial score; inference adds correction only',
              scoring_mask_is_input=False,gradient='Exact gradient of negative globally pooled clipped weighted Pearson; positive curvature approximation' if objective=='correlation' else 'Weighted MSE control')
            completion.write_text(json.dumps(rec,indent=2));records.append(rec);del booster;gc.collect()
    (RUN/'training_complete.json').write_text(json.dumps(dict(models=records,features=DIM,fingerprint=fingerprint()),indent=2));event('train','boost_training_complete',models=len(records))


if __name__=='__main__':main()
