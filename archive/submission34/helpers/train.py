"""Specialize the neural correction for its sole deployed target."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission34.helpers.core import *
from threadpoolctl import threadpool_limits
import psutil


def feature_selection(data):
    path=RUN/'feature_selection.npz'
    if path.exists():return
    net=head26();h=np.array(np.load(ROOT/'runs/v31_hidden_cross/hidden.npy',mmap_mode='r'),np.float64)
    y=np.array(data['y'][:,1],np.float64);w=np.array(data['source'],np.float64)*abs(y);w/=w.sum()
    out=net.out.weight.detach().numpy()[1].astype(np.float64);project=net.project.weight.detach().numpy().astype(np.float64);skip=net.skip.weight.detach().numpy()[1].astype(np.float64)
    d=(out[:32]+2*h*out[32:])*(1-h*h);mu=d.T@w;second=d.T@(w[:,None]*d);impact=skip*skip+2*skip*(project.T@mu)+np.sum(project*(second@project),axis=0)
    mean=np.zeros(922);square=np.zeros(922)
    for a in range(0,len(h),4096):
        b=min(a+4096,len(h));q=np.array(data['q'][a:b],np.float64)/128;mean+=q.T@w[a:b];square+=(q*q).T@w[a:b]
    importance=np.maximum(impact,0)*np.maximum(square-mean*mean,0);selected=np.sort(np.argsort(importance)[-512:]).astype(np.int64)
    np.savez(path,selected=selected,importance=importance,q_mean=mean.astype(np.float32),selection_or_audit_labels=False)


def main():
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    data={k:np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','y','base','source')};feature_selection(data);n=len(data['q'])
    obj=json.loads((ROOT/'runs/v25_deep_residual/scored_objective.json').read_text());beta=float(obj['beta'][1]);bias=float(obj['bias'][1])
    y=np.array(data['y'][:,1],np.float64);base=np.array(data['base'][:,1],np.float64);source=np.array(data['source'],np.float64);active=(abs(base)<2).astype(np.float64)
    target=(active/(active+.02)*(beta*y+bias-base)).astype(np.float32);weight=(source*abs(y)*(active+.02)).astype(np.float32);denom=max(float(np.mean(weight*target**2)),1e-4)
    batch=4096;chunks=math.ceil(n/batch);epochs=8
    for mode in ('full32','sparse64'):
        if (RUN/f'{mode}_complete.json').exists():continue
        torch.manual_seed(340624);net=Head(mode);net.train();ema={k:v.clone() for k,v in net.state_dict().items()}
        optimizer=torch.optim.AdamW([dict(params=net.skip.parameters(),lr=5e-5,base_lr=5e-5),dict(params=list(net.project.parameters())+list(net.out.parameters()),lr=1e-4,base_lr=1e-4)],weight_decay=1e-3)
        checkpoint=RUN/f'{mode}_checkpoint.pt';updates=0;start_epoch=0
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False);net.load_state_dict(state['model']);ema=state['ema'];optimizer.load_state_dict(state['optimizer']);updates=state['updates'];start_epoch=state['next_epoch'];torch.set_rng_state(state['rng'])
        start=time.perf_counter()
        for epoch in range(start_epoch,epochs):
            sumloss=0.
            for chunk in np.random.default_rng(340630+epoch).permutation(chunks):
                a=int(chunk)*batch;b=min(a+batch,n);q=torch.from_numpy(np.array(data['q'][a:b],np.float32)/128);t=torch.from_numpy(target[a:b]);w=torch.from_numpy(weight[a:b])
                pred=net(q)[:,1];loss=(w*(pred-t).square()).mean()/denom;assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5)
                ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/(epochs*chunks)))/2)
                for group in optimizer.param_groups:group['lr']=group['base_lr']*ratio
                optimizer.step();updates+=1;sumloss+=float(loss.detach())*(b-a)
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for k,v in net.state_dict().items():
                        if v.is_floating_point():ema[k].mul_(decay).add_(v,alpha=1-decay)
                        else:ema[k].copy_(v)
            state=dict(model=net.state_dict(),ema=ema,optimizer=optimizer.state_dict(),updates=updates,next_epoch=epoch+1,rng=torch.get_rng_state())
            tmp=checkpoint.with_suffix('.tmp.pt');torch.save(state,tmp);atomic_replace(tmp,checkpoint);torch.save(state,RUN/f'{mode}_epoch_{epoch+1}.pt')
            event('target1_specialist_training',mode=mode,epoch=epoch+1,total_epochs=epochs,rows=n,loss=sumloss/n,seconds=round(time.perf_counter()-start,1))
        (RUN/f'{mode}_complete.json').write_text(json.dumps(dict(mode=mode,epochs=epochs,rows=n,target1_only=True,selection_or_audit_labels=False),indent=2))
    (RUN/'training_complete.json').write_text(json.dumps(dict(modes=['full32','sparse64'],epochs=epochs,rows=n,target1_only=True),indent=2));event('target1_specialist_training_complete')


if __name__=='__main__':main()
