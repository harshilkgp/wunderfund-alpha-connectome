"""Joint full-backbone BPTT and nonlinear ensemble correction, resumable."""
from core import *
import argparse,json,time,math,hashlib
from threadpoolctl import threadpool_limits


def save(path,value):
    tmp=path.with_suffix('.tmp.pt');torch.save(value,tmp)
    for attempt in range(10):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.3)


def status(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    path=RUN/'status.json';tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path)
    print(json.dumps(d),flush=True)


def main(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    threadpool_limits(limits=1);torch.manual_seed(110103)
    plan=json.loads((ROOT/'runs/v9_recurrent/cache_plan.json').read_text());n=plan['windows']
    progress=json.loads((RUN/'train_cache/progress.json').read_text());assert progress['sequences']==len(plan['records'])
    raw={k:np.load(RUN/f'train_cache/{k}.npy',mmap_mode='r') for k in ('raw','initial0','initial1','tcn')}
    fixed={k:np.load(OLD_CACHE/f'{k}.npy',mmap_mode='r') for k in ('fixed','target','row_weight')}
    total=np.zeros(2);count=0
    for start in range(0,n,64):
        y=np.asarray(fixed['target'][start:start+64],np.float64);w=abs(y)*np.asarray(fixed['row_weight'][start:start+64],np.float64)[...,None]
        total+=(w*y*y).sum((0,1));count+=y.shape[0]*y.shape[1]
    denom=torch.from_numpy(np.maximum(total/count,1e-4).astype(np.float32))
    model=JointNet();opt=optimizer(model,args.lr);base_lrs=[args.lr,2e-4]
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    ema={k:v.clone() for k,v in initial.items()};done=0;updates=0
    fingerprint=hashlib.sha256((RUN/'train_cache/manifest.json').read_bytes()).hexdigest()
    cp=RUN/'checkpoint.pt'
    if cp.exists():
        s=torch.load(cp,map_location='cpu',weights_only=False)
        assert s['fingerprint']==fingerprint and s['epochs']==args.epochs and s['batch']==args.batch and s['lr']==args.lr
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);ema=s['ema'];initial=s['initial']
        done=s['windows'];updates=s['updates'];torch.set_rng_state(s['rng_state'])
    model.train();start=time.perf_counter();first=done;total_windows=n*args.epochs
    loss_sum=0.;loss_n=0
    def state():
        return dict(model=model.state_dict(),ema=ema,initial=initial,optimizer=opt.state_dict(),rng_state=torch.get_rng_state(),
            windows=done,updates=updates,epochs=args.epochs,batch=args.batch,lr=args.lr,fingerprint=fingerprint,
            loss_denominators=denom.numpy(),supervised_rows=done*STEPS,context_rows=done*(WARM+STEPS),
            method='Both GRUs and a 266->32->2 nonlinear expert correction trained through1024 own-state warmup and256 supervised steps; frozen CNN and fixed public9 combination')
    for epoch in range(args.epochs):
        if done>=(epoch+1)*n:continue
        order=np.random.default_rng(110104+epoch).permutation(n);skipped=max(done-epoch*n,0)
        for begin in range(skipped,n,args.batch):
            ix=order[begin:begin+args.batch]
            x=torch.from_numpy(np.array(raw['raw'][ix],copy=True))
            states=tuple(torch.from_numpy(np.array(raw[k][ix][None],copy=True)) for k in ('initial0','initial1'))
            f=torch.from_numpy(np.array(fixed['fixed'][ix],copy=True));tcn=torch.from_numpy(np.array(raw['tcn'][ix],copy=True))
            y=torch.from_numpy(np.array(fixed['target'][ix],copy=True));rw=torch.from_numpy(np.array(fixed['row_weight'][ix],copy=True))
            schedule=min((updates+1)/30,1)*(.2+.8*(1+math.cos(math.pi*done/total_windows))/2)
            for g,lr in zip(opt.param_groups,base_lrs):g['lr']=lr*schedule
            with torch.no_grad():warm=model.warm(x[:,:WARM],states)
            pred,_=model(x[:,WARM:],tuple(v.detach() for v in warm),f,tcn)
            loss=(rw[...,None]*y.abs()*(pred-y).square()/denom).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1))
            if not np.isfinite(grad):raise ValueError('Nonfinite joint gradient')
            opt.step()
            with torch.no_grad():
                for key,value in model.state_dict().items():ema[key].lerp_(value,.005)
            done+=len(ix);updates+=1;loss_sum+=float(loss.detach())*len(ix);loss_n+=len(ix)
            if updates%32==0 or begin+args.batch>=n:
                save(cp,state());elapsed=time.perf_counter()-start
                status('joint_bptt',pass_number=epoch+1,windows=done,total=total_windows,updates=updates,
                       recent_loss=loss_sum/max(loss_n,1),gradient_norm=grad,seconds=round(elapsed,1),
                       remaining_minutes=round(elapsed/max(done-first,1)*(total_windows-done)/60,1))
                loss_sum=0.;loss_n=0
        save(RUN/f'epoch_{epoch+1}.pt',state())
    status('training_complete',windows=done,updates=updates,supervised_rows=done*STEPS,context_rows=done*(WARM+STEPS))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=4);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--lr',type=float,default=5e-5)
    main(p.parse_args())
