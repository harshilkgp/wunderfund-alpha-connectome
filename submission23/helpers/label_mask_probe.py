"""Training-only diagnostic: does scoring selection depend on labels given X?"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission23.helpers.core import *
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
import psutil


def main():
    threadpool_limits(1)
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:p.cpu_affinity(cores)
    plan=json.loads((OLD/'cache_plan.json').read_text());indices=[];check=[]
    for item in plan['records']:
        if item['source']=='valid':
            rows=np.arange(item['offset'],item['offset']+item['count'],4)
            indices.extend(rows.tolist());check.extend([item['group']%20==0]*len(rows))
    indices=np.asarray(indices,np.int64);check=np.asarray(check,bool)
    mean,std,_=fixed()
    q=np.load(DATA/'train_cache/x.npy',mmap_mode='r')
    # Exclude validation-fitted GRU states and parent forecasts. Otherwise
    # their in-sample agreement with Y could reveal the fitting mask spuriously.
    f=np.array(q[indices],np.float32)
    x=np.clip((f-mean[:664])/std[:664],-8,8);del f
    target=np.array(np.load(DATA/'train_cache/y.npy',mmap_mode='r')[indices],np.float32)
    mask=np.array(np.load(DATA/'train_cache/scored.npy',mmap_mode='r')[indices],np.int32)
    reports=[]
    for label_features in (False,True):
        xx=np.column_stack((x,target)) if label_features else x
        model=lgb.LGBMClassifier(n_estimators=256,num_leaves=31,max_depth=6,min_child_samples=100,
              learning_rate=.04,reg_lambda=10.,max_bin=63,colsample_bytree=.8,n_jobs=4,
              random_state=240231,verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(xx[~check],mask[~check]);pred=model.booster_.predict(xx[check],num_threads=4)
        d=dict(label_features=label_features,held_group_auc=float(roc_auc_score(mask[check],pred)),
               held_group_logloss=float(log_loss(mask[check],pred)),fit_rows=int((~check).sum()),held_rows=int(check.sum()),
               held_groups=94,scope='Only validfit%4==0; whole groups%20==0 excluded from classifier fitting')
        reports.append(d);print(json.dumps(d),flush=True)
    gain=reports[0]['held_group_logloss']-reports[1]['held_group_logloss']
    d=dict(models=reports,label_conditional_logloss_gain=gain,large_enough_to_explore=bool(gain>=.005),
           feature_scope='664causal inputs/SSM trained on original only; no validation-fitted GRU/forecasts',
           future_labels_are_not_inference_inputs=True,selection_or_audit_groups_used=False)
    (RUN/'label_mask_probe_input_only.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)


if __name__=='__main__':main()
