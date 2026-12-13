"""Memory-bounded LightGBM binning; fixed global-correlation residual targets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission23.helpers.core import *
from threadpoolctl import threadpool_limits
import gc,psutil,shutil


class Features(lgb.Sequence):
    batch_size=4096
    def __init__(self,indices):
        self.indices=indices;self.mean,self.std,self.coef=fixed();self.calls=0;self.open()
    def open(self):
        self.q=np.load(DATA/'train_cache/x.npy',mmap_mode='r');self.h=np.load(OLD/'train_cache/hidden.npy',mmap_mode='r');self.base=np.load(OLD/'train_cache/base.npy',mmap_mode='r')
    def close(self):
        for v in (self.q,self.h,self.base):v._mmap.close()
    def standardized(self,key):
        ix=self.indices[key];scalar=np.ndim(ix)==0;ix=np.atleast_1d(ix)
        f=pack(np.array(self.q[ix],np.float32),np.array(self.h[ix],np.float32),np.array(self.base[ix],np.float32))
        z=np.clip((f-self.mean)/self.std,-8,8);self.calls+=1
        if self.calls%32==0:self.close();self.open()
        return z[0] if scalar else z
    def __len__(self):return len(self.indices)
    def __getitem__(self,key):
        value=quantize(self.standardized(key))
        return value.astype(np.float64) if np.ndim(value)==1 else value


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:p.cpu_affinity(cores)
    plan=json.loads((OLD/'cache_plan.json').read_text());shutil.copy2(OLD/'cache_plan.json',RUN/'cache_plan.json')
    indices=np.arange(0,plan['fit_rows'],4,dtype=np.int64);np.save(RUN/'fit_indices.npy',indices)
    source=Features(indices);mean,std,coef=fixed()
    y=np.array(np.load(DATA/'train_cache/y.npy',mmap_mode='r')[indices],np.float64)
    base=np.array(np.load(OLD/'train_cache/base.npy',mmap_mode='r')[indices],np.float64)
    importance=np.array(np.load(DATA/'focused_weights.npy')[indices],np.float64)
    report=json.loads((OLD/'linear_fit_complete.json').read_text());beta=np.asarray(report['beta'][1]);bias=np.asarray(report['bias'][1])
    desired=(y*beta+bias-base);active=(abs(base)<2).astype(np.float64)
    linear=np.empty_like(base)
    for a in range(0,len(indices),4096):
        b=min(a+4096,len(indices));z=source.standardized(slice(a,b));linear[a:b]=z@coef[:,:DIM].T+coef[:,DIM]
    target=active/(active+.02)*desired-linear
    weights=importance[:,None]*abs(y)*(active+.02)
    params=dict(objective='regression',metric='None',learning_rate=.05,num_leaves=16,max_depth=4,
                min_data_in_leaf=500,lambda_l2=50.,feature_fraction=.8,bagging_fraction=.85,
                bagging_freq=1,max_bin=31,bin_construct_sample_cnt=40000,num_threads=4,
                deterministic=True,force_col_wise=True,feature_pre_filter=False,
                boost_from_average=False,verbosity=-1,seed=230231)
    binary=RUN/'train.bin'
    if not binary.exists():
        event('tree_residual_binning',rows=len(indices),features=DIM)
        ds=lgb.Dataset(source,label=np.zeros(len(indices)),params=params,free_raw_data=True)
        ds.construct();ds.save_binary(str(binary));del ds;gc.collect()
    source.close();del source;gc.collect()
    ds=lgb.Dataset(str(binary),params=params,free_raw_data=True);ds.construct()
    for k in (0,1):
        done=RUN/f'target{k}_complete.json'
        if done.exists():continue
        ds.set_label(target[:,k]);ds.set_weight(weights[:,k]);ds.set_init_score(np.zeros(len(indices)))
        path=RUN/f'target{k}.txt';start=time.perf_counter();event('tree_residual_training_start',target=k)
        def callback(env):
            if (env.iteration+1)%16==0:
                env.model.save_model(str(path));event('tree_residual_training',target=k,trees=env.iteration+1,total=64,seconds=round(time.perf_counter()-start,1))
        callback.order=20
        model=lgb.train(params,ds,num_boost_round=64,callbacks=[callback]);model.save_model(str(path))
        done.write_text(json.dumps(dict(target=k,trees=model.num_trees(),rows=len(indices)),indent=2))
        del model;gc.collect()
    d=dict(rows=len(indices),original_fit_sequences=9546,valid_fit_sequences=469,
           row_rule='Every4th uniformly sampled cached row; original32/valid128 per sequence',
           linear_base='Fixed focused ridge0.001 from22, chosen before23selection',
           source_weights='Training-only scoring propensity on original; .25+.75mask validfit',
           beta=beta.tolist(),bias=bias.tolist(),trees_per_target=64,depth=4,quantization='Round standardized inputs to1/128',
           runtime_lightgbm_dependency=False,inference_scoring_mask=False)
    (RUN/'training_complete.json').write_text(json.dumps(d,indent=2));event('tree_residual_training_complete',rows=len(indices))


if __name__=='__main__':main()
