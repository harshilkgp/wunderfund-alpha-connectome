"""Train spectral memory on original labels only, complete causal sequences."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse,json,math,time,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet,optimizer
from submission10.helpers.data import RUN,Reader,features,normalizer,splits
from submission8.helpers.evaluate import moments,score


def save(path,value):
    tmp=path.with_suffix('.tmp.pt');torch.save(value,tmp)
    for attempt in range(10):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.3)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra)
    path=RUN/'status.json';tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path)
    print(json.dumps(d),flush=True)


def screen(model,ema,norm,sequence_epochs):
    rng=torch.get_rng_state();avg=SpectralNet(**model.config);torch.set_rng_state(rng)
    avg.load_state_dict(ema);avg.eval();model.eval()
    groups=np.random.default_rng(100110).permutation(np.arange(2,1873,4))[:32]
    reader=Reader('valid');totals=np.zeros((2,2,2,6))
    for g in groups:
        x,y,mask=reader.read(int(g));f=features(x,norm);alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        with torch.no_grad():
            xx=torch.from_numpy(f[None])
            for i,net in enumerate((model,avg)):
                p=net(xx,return_states=False)[0].numpy()[0]
                totals[i,0]+=moments(y[mask],p[mask]);totals[i,1]+=moments(y[alt],p[alt])
    scores=score(totals)
    report=dict(sequence_epochs=sequence_epochs,groups=groups.tolist(),raw_official=scores[0,0].tolist(),
                ema_official=scores[1,0].tolist(),raw_every20=scores[0,1].tolist(),ema_every20=scores[1,1].tolist(),
                scope='32 disjoint selection sequences; learning-curve screen, not final validation or public score')
    (RUN/f'screen_{sequence_epochs:05d}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(phase='learning_curve',sequence_epochs=sequence_epochs,
         raw_wp=float(scores[0,0].mean()),ema_wp=float(scores[1,0].mean()))),flush=True)
    model.train()


def main(args):
    RUN.mkdir(exist_ok=True,parents=True);threadpool_limits(limits=1,user_api='blas')
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True);torch.manual_seed(100111)
    norm=normalizer();fit,holdout=splits();checkpoint=RUN/'checkpoint.pt';resumed=None
    if checkpoint.exists():resumed=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=SpectralNet(**resumed['config']) if resumed is not None else SpectralNet();opt=optimizer(model,args.lr)
    base_lrs=[args.lr,args.lr*.2];ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    # Constants from original FIT labels, without per-sequence normalization.
    loss_path=RUN/'loss_normalization.npz'
    if loss_path.exists():
        with np.load(loss_path) as z:denom=torch.from_numpy(z['denominator'])
    else:
        reader=Reader('train');total=np.zeros(2);count=0
        for g in fit[:64]:
            _,y,_=reader.read(int(g));sample=y[99::20].astype(np.float64)
            total+=(abs(sample)*sample**2).sum(0);count+=len(sample)
        del reader
        values=np.maximum(total/count,1e-4).astype(np.float32);np.savez(loss_path,denominator=values,groups=fit[:64])
        denom=torch.from_numpy(values)
    done={};updates=0;sequence_epochs=0;warm_restart_update=0;initialization='Random; independent spectral state-space model, no teachers or organizer weights'
    if resumed is not None:
        s=resumed
        assert s['epochs']==args.epochs and s['batch']==args.batch and s['lr']==args.lr
        assert s['config']==model.config
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);ema=s['ema'];done=s['done']
        updates=s['updates'];sequence_epochs=s['sequence_epochs'];torch.set_rng_state(s['rng_state'])
        warm_restart_update=s.get('warm_restart_update',0);initialization=s.get('initialization',initialization)
    del resumed
    planned=math.ceil(len(fit)/args.batch)*args.epochs;new=0;active=0.;start=time.perf_counter();model.train()
    def state():
        return dict(model=model.state_dict(),ema=ema,optimizer=opt.state_dict(),done=done,
           updates=updates,sequence_epochs=sequence_epochs,rng_state=torch.get_rng_state(),
           epochs=args.epochs,batch=args.batch,lr=args.lr,config=model.config,
           target_rows=sequence_epochs*19901,context_rows=sequence_epochs*20000,
           loss_denominators=denom.numpy(),original_holdout_groups=holdout,actual_torch_threads=torch.get_num_threads(),
           initialization=initialization,warm_restart_update=warm_restart_update,
           training='Original fit sequences only; seed82101 excludes1061 original holdout sequences; complete20k contexts, supervision from99; global |clipY| weighted MSE')
    # Reader and FP control belong to the preparation thread. Bound prefetch to
    # one batch to avoid loading the original Parquet metadata multiple times.
    reader_box={}
    def prepare(batch):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('train')
        fs=[];ys=[]
        for g in batch:
            x,y,_=reader_box['reader'].read(int(g));fs.append(features(x,norm));ys.append(y)
        return np.stack(fs),np.stack(ys)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for epoch in range(args.epochs):
            completed=set(done.get(epoch,[]))
            if len(completed)==len(fit):
                if not (RUN/f'epoch_{epoch+1}.pt').exists():raise RuntimeError('Missing historical spectral epoch checkpoint')
                continue
            order=fit[np.random.default_rng(100112+epoch).permutation(len(fit))]
            todo=[int(g) for g in order if int(g) not in completed]
            if args.max_new_sequences:todo=todo[:max(0,args.max_new_sequences-new)]
            batches=[todo[i:i+args.batch] for i in range(0,len(todo),args.batch)]
            future=pool.submit(prepare,batches[0]) if batches else None
            for pos,batch in enumerate(batches):
                tick=time.perf_counter();f,y=future.result()
                if pos+1<len(batches):future=pool.submit(prepare,batches[pos+1])
                xx=torch.from_numpy(f);yy=torch.from_numpy(y)
                schedule=min((updates-warm_restart_update+1)/50,1)*(.1+.9*(1+math.cos(math.pi*updates/planned))/2)
                for group,lr in zip(opt.param_groups,base_lrs):group['lr']=lr*schedule
                pred,_=model(xx,return_states=False)
                loss=(yy[:,99:].abs()*(pred[:,99:]-yy[:,99:]).square()/denom).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite spectral loss')
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5))
                if not np.isfinite(grad):raise ValueError('Nonfinite spectral gradient')
                opt.step();updates+=1
                with torch.no_grad():
                    decay=min(.995,(1+updates)/(10+updates))
                    for key,value in model.state_dict().items():ema[key].mul_(decay).add_(value,alpha=1-decay)
                completed.update(batch);done[epoch]=sorted(completed);sequence_epochs+=len(batch);new+=len(batch)
                active+=min(time.perf_counter()-tick,60)
                if new%32==0 or pos+1==len(batches):
                    save(checkpoint,state());remaining=len(fit)*args.epochs-sequence_epochs
                    event('spectral_training',pass_number=epoch+1,sequence_epochs=sequence_epochs,total=len(fit)*args.epochs,
                       updates=updates,new_sequences=new,actual_torch_threads=torch.get_num_threads(),active_seconds=round(active,1),wall_seconds=round(time.perf_counter()-start,1),
                       last_loss=float(loss.detach()),gradient_norm=grad,
                       remaining_hours=round(remaining*active/max(new,1)/3600,2))
                if args.screen_every and sequence_epochs%args.screen_every==0:screen(model,ema,norm,sequence_epochs)
                del xx,yy,pred,loss,f,y
            if len(completed)==len(fit):save(RUN/f'epoch_{epoch+1}.pt',state())
            if args.max_new_sequences and new>=args.max_new_sequences:break
    save(checkpoint,state())
    event('training_complete' if sequence_epochs==len(fit)*args.epochs else 'pilot_complete',
          sequence_epochs=sequence_epochs,total=len(fit)*args.epochs,updates=updates)


def run_locked(args):
    import msvcrt
    RUN.mkdir(parents=True,exist_ok=True);handle=(RUN/'training.lock').open('a+b');handle.seek(0);waiting=False
    while True:
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1);break
        except OSError:
            if not waiting:print('Waiting for existing spectral trainer; resumable checkpoint shared safely.',flush=True);waiting=True
            time.sleep(5);handle.seek(0)
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    main(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=2);p.add_argument('--batch',type=int,default=2)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--lr',type=float,default=7e-4)
    p.add_argument('--max-new-sequences',type=int,default=0);p.add_argument('--screen-every',type=int,default=512)
    run_locked(p.parse_args())
