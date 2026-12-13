"""Fit a low-rank nonlinear head with the same frozen Pearson-gradient target."""
from core import *
from threadpoolctl import threadpool_limits
import psutil,math


def main():
    if (RUN/'training_complete.json').exists():return
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,10,12,14,16,18) if v in p.cpu_affinity()])
    data={key:np.load(CACHE/f'{key}.npy',mmap_mode='r') for key in ('q','base','y','source')}
    n=len(data['q'])
    obj=json.loads((ROOT/'runs/v25_deep_residual/scored_objective.json').read_text())
    beta=np.asarray(obj['beta']);bias=np.asarray(obj['bias'])
    y=np.array(data['y'],np.float64);base=np.array(data['base'],np.float64);source=np.array(data['source'],np.float64)
    active=(abs(base)<2).astype(np.float64)
    target=(active/(active+.02)*(y*beta+bias-base)).astype(np.float32)
    weight=(source[:,None]*abs(y)*(active+.02)).astype(np.float32)
    denom=torch.from_numpy(np.maximum((weight*target**2).mean(0),1e-4).astype(np.float32))
    torch.manual_seed(260241)
    net=Head();ema={k:v.clone() for k,v in net.state_dict().items()}
    skip=list(net.skip.parameters());other=list(net.project.parameters())+list(net.out.parameters())
    optimizer=torch.optim.AdamW([dict(params=skip,lr=1e-4),dict(params=other,lr=3e-4)],weight_decay=1e-3)
    batch=4096;chunks=math.ceil(n/batch);updates=0;start_epoch=0
    checkpoint=RUN/'checkpoint.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        net.load_state_dict(state['model']);ema=state['ema'];optimizer.load_state_dict(state['optimizer'])
        start_epoch=state['next_epoch'];updates=state['updates'];torch.set_rng_state(state['rng'])
    start=time.perf_counter()
    net.train()
    for epoch in range(start_epoch,4):
        for chunk in np.random.default_rng(260250+epoch).permutation(chunks):
            a=int(chunk)*batch;b=min(a+batch,n)
            q=torch.from_numpy(np.array(data['q'][a:b],np.float32)/128)
            t=torch.from_numpy(target[a:b]);w=torch.from_numpy(weight[a:b])
            pred=net(q)
            loss=(w*(pred-t).square()/denom).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5)
            ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/(4*chunks)))/2)
            optimizer.param_groups[0]['lr']=1e-4*ratio;optimizer.param_groups[1]['lr']=3e-4*ratio
            optimizer.step();updates+=1
            with torch.no_grad():
                decay=min(.99,(1+updates)/(10+updates))
                for k,v in net.state_dict().items():ema[k].mul_(decay).add_(v,alpha=1-decay)
        state=dict(model=net.state_dict(),ema=ema,optimizer=optimizer.state_dict(),updates=updates,
                   next_epoch=epoch+1,rng=torch.get_rng_state(),rows=n)
        tmp=checkpoint.with_suffix('.tmp.pt');torch.save(state,tmp);atomic_replace(tmp,checkpoint)
        torch.save(state,RUN/f'epoch_{epoch+1}.pt')
        event('dense_neural_training',epoch=epoch+1,total_epochs=4,rows=n,updates=updates,
              loss=float(loss.detach()),seconds=round(time.perf_counter()-start,1))
        data['q']._mmap.close();data['q']=np.load(CACHE/'q.npy',mmap_mode='r')
    result=dict(rows=n,epochs=4,rank=32,initialization='Fixed broad linear correction; zero nonlinear readout',
                architecture='Quantized standardized922->32tanh; signed/squared64->2 plus linear922->2',
                source='Dense scored fitting rows and propensity-weighted original rows, source multiplier0.25',
                selection_or_audit_labels=False,mask_is_inference_input=False,beta=beta.tolist(),bias=bias.tolist())
    (RUN/'training_complete.json').write_text(json.dumps(result,indent=2));event('dense_neural_training_complete',**result)


if __name__=='__main__':main()
