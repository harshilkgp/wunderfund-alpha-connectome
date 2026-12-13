"""Train-only PCA compression of accumulated features; no row subsampling."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
import numpy as np
from threadpoolctl import threadpool_limits
from submission2.helpers.improve_model import RUN

threadpool_limits(1)
with np.load(RUN/'training_stats.npz') as data:
    a,b,groups,rows=data['a'],data['b'],data['groups'],int(data['rows'])
pooled=0.5*(a[0]/a[0,0,0]+a[1]/a[1,0,0])
mean=pooled[0,1:]
cov=pooled[1:,1:]-np.outer(mean,mean)
std=np.sqrt(np.maximum(np.diag(cov),1e-8))
cor=cov/std[:,None]/std[None,:]
eigenvalues,eigenvectors=np.linalg.eigh(cor)
rank=192
axes=eigenvectors[:,-rank:]/std[:,None]
projection=np.zeros((a.shape[-1],rank+1),np.float64)
projection[0,0]=1
projection[1:,1:]=axes
projection[0,1:]=-mean@axes
np.save(RUN/'candidate_projection.npy',projection.astype(np.float32))
pa=np.asarray([projection.T@ak@projection for ak in a])
pb=b@projection
models={}
for ridge in (0.0001,0.001,0.01,0.1):
    coefs=[]
    for k in range(2):
        scale=np.sqrt(np.maximum(np.diag(pa[k]),1e-8))
        gram=pa[k]/scale[:,None]/scale[None,:]
        reg=np.eye(len(scale))*ridge
        reg[0,0]=0
        c=np.linalg.solve(gram+reg,pb[k]/scale)/scale
        coefs.append(projection@c)
    models[f'ridge_{ridge}']=np.stack(coefs,axis=1).astype(np.float32)
np.savez(RUN/'readouts.npz',**models)
report={'rank':rank,'training_sequences':len(groups),'training_target_rows':rows,
        'retained_standardized_variance':float(eigenvalues[-rank:].sum()/eigenvalues.sum())}
(RUN/'projection_pilot.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
