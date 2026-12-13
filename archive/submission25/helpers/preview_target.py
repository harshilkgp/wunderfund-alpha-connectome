"""Selection-only single-target screen while the other target is training."""
from core import *
from submission25.helpers.numeric import heaps,predict_checkpoints
from threadpoolctl import threadpool_limits
import psutil


def main():
    family=sys.argv[1]
    k=int(sys.argv[2])
    threadpool_limits(1)
    p=psutil.Process();p.cpu_affinity([v for v in (0,10,12,14) if v in p.cpu_affinity()])
    models=load_models('broad')
    models[k]=lgb.Booster(model_file=str(RUN/f'{family}_target{k}.txt'))
    arrays=heaps(models)
    total=np.zeros((4,len(BLENDS),2,6))
    ref=np.zeros((2,6))
    start=time.perf_counter()
    for i,g in enumerate(range(2,1873,4)):
        with np.load(RUN/f'features/{g:05d}.npz') as z:d={key:z[key] for key in z.files}
        changes=predict_checkpoints(d['q'],d['linear'],*arrays)[:,:,k]
        with np.load(ROOT/f'runs/v23_shallow_residual/selection_cache/{g:05d}.npz') as z:
            baseline=z['base'][:,k]+np.float32((.25,.125)[k])*(z['tree_focused_64'][:,k]-z['base'][:,k])
        for di,key in enumerate(('scored','alternate')):
            keep=d[key]
            y=d['y'][keep,k:k+1]
            ref[di]+=moments(y,baseline[keep,None])[0]
            for ti,trees in enumerate(CHECKPOINTS):
                for ai,alpha in enumerate(BLENDS):
                    pred=d['base'][:,k]+np.float32(alpha)*changes[ti]
                    total[ti,ai,di]+=moments(y,pred[keep,None])[0]
        if (i+1)%128==0:
            event('single_target_selection',family=family,target=k,groups=i+1,total=468)
    s=score(total)
    r=score(ref)
    ti,ai=np.unravel_index(np.argmax(s[:,:,0]),s[:,:,0].shape)
    result=dict(family=family,target=k,trees=CHECKPOINTS[ti],blend=BLENDS[ai],
                target_score=float(s[ti,ai,0]),target_gain=float(s[ti,ai,0]-r[0]),
                every20_target_gain=float(s[ti,ai,1]-r[1]),seconds=time.perf_counter()-start,
                scope='Selection only; no audit or parameter change')
    (RUN/f'preview_{family}_target{k}.json').write_text(json.dumps(result,indent=2))
    event('single_target_selection_complete',**result)


if __name__=='__main__':main()
