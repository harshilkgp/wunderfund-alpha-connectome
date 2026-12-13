"""Paired sequence bootstrap of frozen candidates on audit validation groups."""
from pathlib import Path
import json
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/selection_v4'

def main():
    d = dict(np.load(ROOT/'runs/refinement_v3/validation_predictions.npz'))
    mask = d['group']%2 == 1
    d = {k:v[mask] for k,v in d.items()}
    old = json.loads((ROOT/'submission3/MODEL.json').read_text())['validation']['candidates']['combo_head']
    configs = {}
    configs['submission3'] = [dict(source=old[f't{k}']['source'],linear_blend=old[f't{k}']['linear_blend'],
                                 linear_scale=old[f't{k}']['linear_scale'],head_blend=old[f't{k}']['blend'],
                                 scale=old[f't{k}']['scale'],power=1.) for k in range(2)]
    for name in ('submission4','submission5'):
        configs[name] = json.loads((ROOT/name/'MODEL.json').read_text())['targets']
    groups, inverse = np.unique(d['group'],return_inverse=True)
    # Sampling units are complete sequences, rather than correlated individual rows.
    counts = np.random.default_rng(20261017).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
    estimates = {}
    for name, config in configs.items():
        correlations = []
        for k,c in enumerate(config):
            p = ((1-c['linear_blend'])*d['reference'][:,k] + c['linear_blend']*d[c['source']][:,k])*c.get('linear_scale',1.)
            p += c['head_blend']*(d['head'][:,k]-d['reference'][:,k])
            p = np.clip(c['scale']*np.sign(p)*np.abs(p)**c['power'],-2,2).astype(np.float64)
            y = np.clip(d['y'][:,k],-2,2).astype(np.float64)
            w = np.abs(y)
            sufficient = np.stack([np.bincount(inverse,weights=v,minlength=len(groups))
                                   for v in (w,w*y,w*p,w*y*y,w*p*p,w*y*p)],axis=1)
            moments = counts@sufficient
            total,sy,sp,syy,spp,syp = moments.T
            correlation = (syp-sy*sp/total)/np.sqrt((syy-sy*sy/total)*(spp-sp*sp/total))
            correlations.append(correlation)
        estimates[name] = np.mean(correlations,axis=0)
    report = dict(unit='validation sequence',split='odd audit groups',sequences=len(groups),replicates=2000,candidates={})
    for name in ('submission4','submission5'):
        differences = estimates[name]-estimates['submission3']
        report['candidates'][name] = dict(mean_gain=float(np.mean(differences)),
                paired_gain_95_percent_interval=np.quantile(differences,[.025,.975]).tolist(),
                fraction_positive=float(np.mean(differences>0)))
    (RUN/'audit_uncertainty.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
