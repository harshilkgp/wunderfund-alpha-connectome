"""Reuse fit-only sufficient statistics; simplify before retesting selection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission32.helpers.core import *
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(4);source=ROOT/'runs/v31_hidden_cross/fit_statistics.npz'
    with np.load(source) as z:d={k:z[k] for k in z.files}
    diagonal=32+np.flatnonzero(UPPER[0]==UPPER[1]);families=dict(linear=np.arange(32),diagonal=np.r_[np.arange(32),diagonal],full=np.arange(560));names=[]
    for family,ix in families.items():
        ridges=(3.,10.,30.,100.) if family=='full' else (.0001,.001,.01,.1,1.,10.)
        for ridge in ridges:
            coef=np.zeros(560);local=np.linalg.solve(1.1*d['gram'][np.ix_(ix,ix)]+ridge*np.eye(len(ix)),d['rhs'][ix])/d['std'][ix];coef[ix]=local
            intercept=float(d['target_mean'])/1.1-np.dot(d['mean'],coef);matrix=np.zeros((32,32));matrix[UPPER]=coef[32:];matrix=(matrix+matrix.T)*.5
            name=f'{family}_ridge{ridge:g}';names.append(name)
            np.savez(RUN/f'{name}.npz',quadratic=matrix.astype(np.float32),linear=coef[:32].astype(np.float32),bias=np.float32(intercept))
    report=dict(names=names,fit_statistics_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        rows=734626,selection_or_audit_labels=False,all_neural_weights_frozen=True,families=list(families),
        reason='Prior selection preferred strongest ridge and smallest blend; compare simpler linear/diagonal bases and extend shrinkage')
    (RUN/'training_complete.json').write_text(json.dumps(report,indent=2));event('regularized_hidden_training_complete',**report)


if __name__=='__main__':main()
