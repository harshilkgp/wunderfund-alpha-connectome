"""Fit-only importance weighting for the hidden scoring population.

The scoring indicator supervises a training-only classifier of causal inputs.
The classifier is not packaged and never supplies an inference feature.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import *


def main():
    path=RUN/'propensity_report.json'
    if path.exists():return json.loads(path.read_text())
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score,log_loss
    plan=json.loads((RUN/'cache_plan.json').read_text());original=plan['original_fit_rows'];n=plan['fit_rows']
    x=np.load(RUN/'train_cache/x.npy',mmap_mode='r');mask=np.load(RUN/'train_cache/scored.npy',mmap_mode='r')
    # Keep whole sequence groups apart in this diagnostic; never use selection.
    indices=[];fold=[]
    for item in plan['records']:
        if item['source']=='valid':
            rows=np.arange(item['offset'],item['offset']+item['count'],4)
            indices.extend(rows.tolist());fold.extend([item['group']%20==0]*len(rows))
    indices=np.asarray(indices,np.int64);fold=np.asarray(fold,bool)
    xx=np.array(x[indices],np.float32);yy=np.asarray(mask[indices],np.int32)
    def create():return lgb.LGBMClassifier(n_estimators=120,num_leaves=7,max_depth=3,
        learning_rate=.05,min_child_samples=300,max_bin=31,reg_lambda=10.,
        colsample_bytree=.7,n_jobs=4,random_state=210297,verbosity=-1)
    model=create();model.fit(xx[~fold],yy[~fold]);p=model.booster_.predict(xx[fold],num_threads=4)
    auc=float(roc_auc_score(yy[fold],p));rate=float(yy[~fold].mean())
    d=dict(heldout_group_auc=auc,heldout_logloss=float(log_loss(yy[fold],p)),
           null_logloss=float(log_loss(yy[fold],np.full(fold.sum(),rate))),
           heldout_groups=94,fit_rows=int((~fold).sum()),check_rows=int(fold.sum()),
           enabled=bool(auc>=.75),scoring_mask_is_inference_input=False,
           classifier_is_packaged=False,source='Only validfit%4==0; diagnostic fold%20==0',
           rule='Enable only at held-sequence AUC>=.75; original weights clip(Pscore/fitrate,.25,4), valid .25+.75mask')
    if d['enabled']:
        model=create();model.fit(xx,yy);model.booster_.save_model(str(RUN/'propensity_model.txt'))
        weights=np.lib.format.open_memmap(RUN/'focused_weights.npy',mode='w+',dtype=np.float32,shape=(n,))
        for a in range(0,original,16384):
            b=min(a+16384,original);prob=model.booster_.predict(np.array(x[a:b],np.float32),num_threads=4)
            weights[a:b]=np.clip(prob/rate,.25,4)
        weights[original:]=.25+.75*np.asarray(mask[original:n],np.float32)
        d['original_weight_mean']=float(weights[:original].mean());weights.flush();weights._mmap.close()
    path.write_text(json.dumps(d,indent=2));event('fit_only_propensity_check',**d);return d


if __name__=='__main__':main()
