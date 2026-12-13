"""Check the fit-only global-WP surrogate against finite-difference scorer loss."""
from pathlib import Path
import json
import numpy as np


def main():
    rng=np.random.default_rng(162205);n=511
    y=np.clip(rng.normal(size=(n,2)),-2,2);p=.7*y+rng.normal(scale=.7,size=(n,2));source=rng.uniform(.25,1,size=n)
    w=source[:,None]*abs(y);total=w.sum(0);my=(w*y).sum(0)/total;vy=(w*(y-my)**2).sum(0)/total
    clipped=np.clip(p,-2,2);mp=(w*clipped).sum(0)/total;vp=(w*(clipped-mp)**2).sum(0)/total
    cov=(w*(y-my)*(clipped-mp)).sum(0)/total;beta=vp/cov;bias=mp-beta*my
    denominator=2*beta*(total/n)*np.sqrt(vy*vp);pseudo=y*beta+bias
    analytic=w*(clipped-pseudo)/(n*denominator)*(abs(p)<2)
    def loss(values):
        pp=np.clip(values,-2,2);mean=(w*pp).sum(0)/total
        var=(w*(pp-mean)**2).sum(0)/total;co=(w*(y-my)*(pp-mean)).sum(0)/total
        return -float((co/np.sqrt(vy*var)).mean())
    errors=[];saturated=0
    for flat in rng.choice(n*2,128,replace=False):
        i,j=divmod(int(flat),2);eps=1e-5;plus=p.copy();minus=p.copy();plus[i,j]+=eps;minus[i,j]-=eps
        actual=(loss(plus)-loss(minus))/(2*eps);errors.append(abs(actual-analytic[i,j]));saturated+=int(abs(p[i,j])>2)
    error=float(max(errors));assert error<1e-8,error
    report=dict(coordinates=128,max_gradient_error=error,saturated_coordinates=saturated,clipped_prediction_gradient_verified=True,
                scope='Deterministic initial epoch moment surrogate equals actual weighted mean global-WP gradient. Dropout, moment drift within each epoch and anchoring add regularization.')
    root=Path(__file__).resolve().parents[2];folder=root/'runs/v16_conditional';folder.mkdir(exist_ok=True,parents=True)
    (folder/'metric_gradient_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
