"""Sequence-paired bootstrap for a frozen readout; never tune on audit output."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json
import numpy as np
from threadpoolctl import threadpool_limits
from utils import weighted_pearson

def main(args):
    threadpool_limits(1);run=ROOT/f'runs/{args.family}_v6'
    report=json.loads((run/f'{args.name}_report.json').read_text())
    with np.load(run/f'{args.name}_validation.npz') as d:
        selection=d['scored']&(d['group']%4==2) if args.family=='adapt' else d['scored']&(d['group']%2==0)
        calibration_scores=[]
        for k in range(2):
            raw=d['raw'][selection,k];y=d['y'][selection,k]
            calibration_scores.append(max(weighted_pearson(y,scale*np.sign(raw)*np.abs(raw)**power)
                                          for power in (.85,1.) for scale in (.75,1.,1.25,1.5)))
        mask=d['scored']&(d['group']%2==1)
        groups,inverse=np.unique(d['group'][mask],return_inverse=True)
        counts=np.random.default_rng(20261018).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
        estimates={}
        for kind in ('old','new'):
            scores=[]
            for k,cfg in enumerate(report['targets']):
                y=d['y'][mask,k].astype(np.float64)
                if kind=='old':p=d['old'][mask,k]
                else:
                    z=d['raw'][mask,k]+cfg['blend']*d[cfg['source']][mask,k]
                    p=cfg['scale']*np.sign(z)*np.abs(z)**cfg['power']
                p=np.clip(p,-2,2).astype(np.float64);w=np.abs(y)
                sufficient=np.stack([np.bincount(inverse,weights=v,minlength=len(groups)) for v in (w,w*y,w*p,w*y*y,w*p*p,w*y*p)],axis=1)
                total,sy,sp,syy,spp,syp=(counts@sufficient).T
                scores.append((syp-sy*sp/total)/np.sqrt((syy-sy*sy/total)*(spp-sp*sp/total)))
            estimates[kind]=np.mean(scores,axis=0)
    gains=estimates['new']-estimates['old']
    result=dict(unit='complete validation sequence',audit_groups=len(groups),replicates=len(gains),
                mean_gain=float(gains.mean()),gain_95_percent_interval=np.quantile(gains,[.025,.975]).tolist(),
                fraction_positive=float(np.mean(gains>0)),
                best_calibration_only_selection_scores=calibration_scores,
                selection_gain_beyond_calibration_only=float(np.mean(report['scores']['selection']['new'])-np.mean(calibration_scores)),
                limitation='Measures local sequence sampling uncertainty, not hidden-test distribution shift; base models used these groups in earlier evaluations.')
    (run/f'{args.name}_audit_uncertainty.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['rich','adapt'],default='adapt');p.add_argument('--name',default='final');main(p.parse_args())
