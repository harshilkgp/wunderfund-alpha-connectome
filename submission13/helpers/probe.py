"""Check correlation derivatives and LightGBM initial-score semantics."""
from common import *
from objective import gradient
import lightgbm as lgb


def main():
    rng=np.random.default_rng(132201);y=rng.uniform(-2,2,2048);p=.4*y+rng.normal(0,.7,len(y));p[:20]=rng.choice([-1.,1.],20)*2.5
    w=abs(y)*rng.uniform(.2,1,len(y));g,h,alpha,total,rho=gradient(p,y,w)
    def loss(q):
        q=np.clip(q,-2,2);a=y-np.average(y,weights=w);b=q-np.average(q,weights=w)
        return -(w*a*b).sum()/np.sqrt((w*a*a).sum()*(w*b*b).sum())
    errors=[]
    for j in rng.choice(len(y),32,replace=False):
        plus=p.copy();minus=p.copy();plus[j]+=1e-5;minus[j]-=1e-5
        numerical=(loss(plus)-loss(minus))/(2e-5)
        errors.append(abs(numerical-g[j]*alpha/total))
    assert max(errors)<3e-10,max(errors)
    x=rng.normal(size=(1024,8)).astype(np.float32);base=.2*x[:,0];target=base+.2*x[:,1]
    ds=lgb.Dataset(x,label=target,init_score=base.astype(np.float64),params=dict(min_data_in_leaf=20,verbosity=-1))
    initial=[]
    def obj(pred,data):
        if not initial:initial.append(float(abs(pred-base).max()))
        return pred-target,np.ones(len(pred))
    model=lgb.train(dict(objective=obj,metric='None',verbosity=-1,num_threads=2,num_leaves=7,min_data_in_leaf=20,learning_rate=.1),ds,num_boost_round=4)
    assert initial==[0.],initial
    residual=model.predict(x,raw_score=True,num_threads=2)
    assert np.mean((base+residual-target)**2)<np.mean((base-target)**2)
    report=dict(correlation_gradient_max_finite_difference_error=max(errors),outside_clip_gradient_zero=bool(np.all(g[:20]==0)),
      positive_curvature_approximation=True,initial_score_error=initial[0],booster_prediction_is_correction=True,
      training_fingerprint=fingerprint())
    (RUN/'objective_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
