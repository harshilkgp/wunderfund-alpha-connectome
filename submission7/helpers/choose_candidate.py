"""Choose tree family, base and shrinkage on the 468 selection sequences only."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,shutil
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from submission7.helpers.audit_adapt import moments,score,calibrated
RUN=ROOT/'runs/v7_adapt_tree'


def main():
    threadpool_limits(1);names=('pilot','final','corr');configs=[(name,base,blend) for name in names for base in (4,6) for blend in (0.,.1,.25,.5,.75,1.)]
    models={name:[lgb.Booster(model_file=str(RUN/f'{name}_t{k}.txt')) for k in range(2)] for name in names}
    with np.load(ROOT/'runs/adapt_v6/final_validation.npz') as d:
        ids=d['group'];raw4=d['raw'];raw6=raw4+.25*d['fraction_1.0_ridge_1.0'];mask=d['scored'];yy=d['y']
    starts=np.searchsorted(ids,np.arange(1874));totals=np.zeros((len(configs),2,6));rows=0
    for pos,g in enumerate(range(2,1873,4)):
        with np.load(RUN/'cache'/f'{g:05d}.npz') as d:x=d['x'];y=d['y'];r=d['raw']
        a,b=starts[g:g+2];keep=mask[a:b]
        np.testing.assert_array_equal(y,yy[a:b][keep]);np.testing.assert_allclose(r,raw4[a:b][keep],atol=2e-6,rtol=2e-6)
        bases={4:r,6:raw6[a:b][keep]}
        trees={name:np.column_stack([m.predict(x,num_threads=1) for m in pair]) for name,pair in models.items()}
        for i,(name,base,blend) in enumerate(configs):
            z=bases[base]+blend*trees[name]
            p=np.column_stack([calibrated(z[:,k],k) for k in range(2)])
            totals[i]+=moments(y,p)
        rows+=len(y)
        if (pos+1)%64==0:print(json.dumps(dict(selection_groups=pos+1,selection_rows=rows)),flush=True)
    scores=np.array([score(m) for m in totals]);targets=[]
    for k in range(2):
        ix=int(np.argmax(scores[:,k]));name,base,blend=configs[ix]
        source=json.loads((RUN/f'{name}_selection.json').read_text())
        targets.append(dict(target=k,source=name,base=f'submission{base}',blend=blend,
                            selection=float(scores[ix,k]),source_training=source))
        shutil.copy2(RUN/f'{name}_t{k}.txt',RUN/f'chosen_t{k}.txt')
    report=dict(training_sequences=469,training_rule='All adapted components train only valid group%4==0; original backbone/readout additionally use original train.',
                selection_sequences=468,selection_rows=rows,targets=targets,
                candidates=[dict(name=c[0],base=c[1],blend=c[2],scores=scores[i].tolist()) for i,c in enumerate(configs)],
                audit_used_for_selection=False)
    (RUN/'chosen_selection.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(targets=targets)),flush=True)


if __name__=='__main__':main()
