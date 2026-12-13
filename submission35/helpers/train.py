"""Add capacity while preserving every existing input and initial prediction."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission35.helpers.core import *
from threadpoolctl import threadpool_limits
import psutil


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('joint','target1','all'),default='all');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    data={k:np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','y','base','source')};n=len(data['q'])
    obj=json.loads((ROOT/'runs/v25_deep_residual/scored_objective.json').read_text());beta=np.array(obj['beta']);bias=np.array(obj['bias'])
    y=np.array(data['y'],np.float64);base=np.array(data['base'],np.float64);source=np.array(data['source'],np.float64);active=(abs(base)<2).astype(np.float64)
    target=(active/(active+.02)*(beta*y+bias-base)).astype(np.float32);weight=(source[:,None]*abs(y)*(active+.02)).astype(np.float32);denom=torch.from_numpy(np.maximum(np.mean(weight*target**2,axis=0),1e-4).astype(np.float32))
    with torch.no_grad():
        net=Head();net.eval();probe=torch.from_numpy(np.array(data['q'][:256],np.float32)/128);original=head26();error=float((net(probe)-original(probe)).abs().max());assert error<1e-6,error
    (RUN/'initial_parity.json').write_text(json.dumps(dict(rows=256,max_error=error),indent=2))
    batch=4096;chunks=math.ceil(n/batch);epochs=8
    for mode in (('joint','target1') if args.mode=='all' else (args.mode,)):
        if (RUN/f'{mode}_complete.json').exists():continue
        torch.manual_seed(350624);net=Head(mode);net.train();ema={k:v.clone() for k,v in net.state_dict().items()}
        optimizer=torch.optim.AdamW([dict(params=net.skip.parameters(),lr=5e-5,base_lr=5e-5),dict(params=list(net.project.parameters())+list(net.out.parameters()),lr=1e-4,base_lr=1e-4)],weight_decay=1e-3)
        checkpoint=RUN/f'{mode}_checkpoint.pt';updates=0;start_epoch=0
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False);net.load_state_dict(state['model']);ema=state['ema'];optimizer.load_state_dict(state['optimizer']);updates=state['updates'];start_epoch=state['next_epoch'];torch.set_rng_state(state['rng'])
        start=time.perf_counter()
        for epoch in range(start_epoch,epochs):
            sumloss=0.
            for chunk in np.random.default_rng(350630+epoch).permutation(chunks):
                a=int(chunk)*batch;b=min(a+batch,n);q=torch.from_numpy(np.array(data['q'][a:b],np.float32)/128);t=torch.from_numpy(target[a:b]);w=torch.from_numpy(weight[a:b]);pred=net(q)
                losses=w*(pred-t).square()/denom;loss=losses.mean() if mode=='joint' else losses[:,1].mean();assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5)
                ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/(epochs*chunks)))/2)
                for group in optimizer.param_groups:group['lr']=group['base_lr']*ratio
                optimizer.step();updates+=1;sumloss+=float(loss.detach())*(b-a)
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for k,v in net.state_dict().items():ema[k].mul_(decay).add_(v,alpha=1-decay)
            state=dict(model=net.state_dict(),ema=ema,optimizer=optimizer.state_dict(),updates=updates,next_epoch=epoch+1,rng=torch.get_rng_state())
            tmp=checkpoint.with_suffix('.tmp.pt');torch.save(state,tmp);atomic_replace(tmp,checkpoint);torch.save(state,RUN/f'{mode}_epoch_{epoch+1}.pt')
            event('full64_training',mode=mode,epoch=epoch+1,total_epochs=epochs,rows=n,loss=sumloss/n,seconds=round(time.perf_counter()-start,1))
        (RUN/f'{mode}_complete.json').write_text(json.dumps(dict(mode=mode,epochs=epochs,rows=n,selection_or_audit_labels=False),indent=2))
    if all((RUN/f'{m}_complete.json').exists() for m in ('joint','target1')):(RUN/'training_complete.json').write_text(json.dumps(dict(modes=['joint','target1'],epochs=epochs,rows=n),indent=2))
    event('full64_training_finished')


if __name__=='__main__':main()
