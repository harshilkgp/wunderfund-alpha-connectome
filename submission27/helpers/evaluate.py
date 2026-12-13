"""Select causal forecast smoothing/extrapolation without refitting the model."""
from core import *
from threadpoolctl import threadpool_limits
import psutil,argparse


def select():
    total=np.zeros((len(SPANS),len(MIXES),2,2,6));refs=np.zeros((2,2,6))
    start=time.perf_counter()
    for i,g in enumerate(range(2,1873,4)):
        with np.load(RUN/f'forecasts/{g:05d}.npz') as z:d={k:z[k] for k in z.files}
        p=d['pred'];y=d['y'];sm=smooth(p,np.asarray(SPANS,np.int64))
        masks=(d['scored'],(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0))
        for di,keep in enumerate(masks):
            refs[di]+=moments(y[keep],p[keep])
            for si in range(len(SPANS)):
                for mi,mix in enumerate(MIXES):
                    pred=p+np.float32(mix)*(sm[si]-p)
                    total[si,mi,di]+=moments(y[keep],pred[keep])
        if (i+1)%96==0 or i+1==468:event('forecast_filter_selection',groups=i+1,total=468)
    s=score(total);r=score(refs)
    indices=[np.unravel_index(np.argmax(s[:,:,0,k]),s[:,:,0,k].shape) for k in (0,1)]
    targets=[float(s[indices[k][0],indices[k][1],0,k]) for k in (0,1)]
    config=dict(spans=[SPANS[ix[0]] for ix in indices],mixes=[MIXES[ix[1]] for ix in indices],
                target_scores=targets,selection_score=float(np.mean(targets)),public23_selection_score=float(r[0].mean()),
                selection_gain_vs_public23=float(np.mean(targets)-r[0].mean()),
                alternate_target_scores=[float(s[indices[k][0],indices[k][1],1,k]) for k in (0,1)],
                public23_every20=r[1].tolist(),minimum_selection_gain=.0003,
                selection_sequences=468,rule='Per-target causal EMA spans2/4/8/16/32/64/128 and mixing-1/-.5/0/.25/.5/.75/1; zero is exact parent',
                audit_rule='Freeze before936odd validation; official gain>.0003 and paired95% interval positive',
                public_score=None,known_public_best=.65534)
    np.savez(RUN/'selection_moments.npz',moments=total,reference=refs)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('forecast_filter_selection_frozen',**config)
    return config


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    threadpool_limits(1)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6) if v in p.cpu_affinity()])
    path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select()
    if args.audit:audit(config)


def selected(pred,config):
    sm=smooth(pred,np.asarray(config['spans'],np.int64))
    average=np.column_stack((sm[0,:,0],sm[1,:,1]))
    return pred+np.asarray(config['mixes'],np.float32)*(average-pred)


def paired(values):
    scores=score(values.sum(0));rng=np.random.default_rng(270260);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0))
        draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    return scores,np.quantile(draws,[.025,.975],axis=0)


def audit(config):
    if config['selection_gain_vs_public23']<.0003:
        event('forecast_filter_rejected_on_selection',gain=config['selection_gain_vs_public23']);return
    values=[]
    for i,g in enumerate(range(1,1873,2)):
        with np.load(RUN/f'forecasts/{g:05d}.npz') as z:p=z['pred'];y=z['y'];m=z['scored']
        pred=selected(p,config)
        masks=(m,(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0))
        values.append(np.asarray([[moments(y[keep],q[keep]) for q in (pred,p)] for keep in masks]))
        if (i+1)%192==0 or i+1==936:event('forecast_filter_frozen_audit',groups=i+1,total=936)
    values=np.asarray(values);s,ci=paired(values);gain=s[:,0].mean(1)-s[:,1].mean(1)
    expected=json.loads((ROOT/'runs/v23_shallow_residual/audit_report.json').read_text())
    np.testing.assert_allclose(s[0,1],[expected['official'][k] for k in ('t0','t1')],atol=2e-6,rtol=0)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(official=result(s[0,0]),public23=result(s[0,1]),every20=result(s[1,0]),public23_every20=result(s[1,1]),
                gain_vs_public23=gain.tolist(),paired_bootstrap_interval95=ci.tolist(),validation_audit_sequences=936,
                quality_gate_passed=bool(gain[0]>.0003 and ci[0,0]>0),public_score=None,known_public_best=.65534,
                limitation='Supplied validation reused previously; frozen parent inherited original-holdout label exposure')
    np.savez(RUN/'audit_moments.npz',validation=values)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('forecast_filter_audit_complete',**report)


if __name__=='__main__':main()
