from pathlib import Path
import os,sys,json,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb
from scipy.signal import lfilter
from sklearn.metrics import roc_auc_score,average_precision_score
from utils import FEATURE_COLUMNS
start=time.time();pf=pq.ParquetFile(ROOT/'datasets/valid.parquet');records=[]
groups=np.sort(np.random.default_rng(7019).choice(np.arange(0,pf.num_row_groups,2),128,replace=False))
for n,g in enumerate(groups):
    d=pf.read_row_group(int(g),use_threads=False)
    x=np.column_stack([d[k].to_numpy() for k in FEATURE_COLUMNS]).astype(np.float32)
    dx=np.concatenate([np.zeros((1,112),np.float32),np.diff(x,axis=0)])
    ix=np.sort(np.random.default_rng(9000+g).choice(np.arange(99,20000),512,replace=False))
    y=np.column_stack([d[k].to_numpy() for k in ('t0','t1')])[ix]
    mask=d['is_scored'].to_numpy()[ix]
    records.append((np.concatenate([np.clip(x[ix],-6,6),np.clip(dx[ix],-6,6),np.clip(np.abs(dx[ix]),0,6)],axis=1),y,mask,np.full(len(ix),g)))
X,y,m,g=[np.concatenate([r[i] for r in records]) for i in range(4)]
a=g%4==0;b=g%4==2
model=lgb.LGBMClassifier(n_estimators=200,num_leaves=15,max_depth=5,learning_rate=.05,min_child_samples=250,n_jobs=2,verbosity=-1,reg_lambda=20,max_bin=63)
model.fit(X[a],m[a],eval_set=[(X[b],m[b])],callbacks=[lgb.early_stopping(25,verbose=False)])
p=model.predict_proba(X[b])[:,1]
names=list(FEATURE_COLUMNS)+['delta_'+k for k in FEATURE_COLUMNS]+['abs_delta_'+k for k in FEATURE_COLUMNS]
importance=model.booster_.feature_importance(importance_type='gain')
report={'seconds':time.time()-start,'train_groups':len(np.unique(g[a])),'test_groups':len(np.unique(g[b])),'mask_fraction':float(m.mean()),'mask_auc':float(roc_auc_score(m[b],p)),'mask_average_precision':float(average_precision_score(m[b],p)),'mask_prediction_quantiles':np.quantile(p,[0,.1,.5,.9,1]).tolist(),'top_features':[(names[i],float(importance[i])) for i in np.argsort(importance)[-20:][::-1]],'target_summary':{str(mask):{'count':int((m==mask).sum()),'abs_y':np.mean(np.abs(y[m==mask]),axis=0).tolist(),'fraction_zero':np.mean(y[m==mask]==0,axis=0).tolist(),'fraction_gt2':np.mean(np.abs(y[m==mask])>=2,axis=0).tolist()} for mask in [False,True]}}
print(json.dumps(report,indent=2));(ROOT/'runs/v7_audit/mask_profile.json').write_text(json.dumps(report,indent=2))
