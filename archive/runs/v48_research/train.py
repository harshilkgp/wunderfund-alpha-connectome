"""Large teacher and compact supervised control, using fitting data only."""
from common import *
import argparse


def train(kind):
    if (RUN/f'{kind}_complete.json').exists():
        return
    torch.manual_seed(481028+(kind=='teacher'))
    dd=data(); n=len(dd['q'])
    ref=np.array(dd['reference']);base=np.array(dd['fixed'])
    y=np.clip(np.array(dd['y']),-2,2);source=np.array(dd['source'])
    residual,weight,obj=objective(y,ref,source)
    target=ref+residual
    denom=np.maximum((weight*residual**2).sum(0)/np.maximum(weight.sum(0),1e-6),.05).astype(np.float32)
    net=Teacher() if kind=='teacher' else parent()
    if kind!='teacher':net.dropout.p=.1
    net.train()
    lr=.0003 if kind=='teacher' else .0001
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    ema={k:v.clone() for k,v in net.state_dict().items()}
    checkpoint=RUN/f'{kind}_checkpoint.pt'
    first=0;updates=0;epochs=12
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        net.load_state_dict(saved['model']);ema=saved['ema'];optimizer.load_state_dict(saved['optimizer'])
        first=saved['epoch'];updates=saved['updates'];torch.set_rng_state(saved['rng'])
    batch=2048;chunks=math.ceil(n/batch);start=time.perf_counter()
    # Shuffle contiguous 128-row sequence fragments, then rows within a batch.
    # This mixes independent sequences while retaining bounded disk reads.
    for epoch in range(first,epochs):
        fragments=np.random.default_rng(480301+epoch).permutation(math.ceil(n/128))
        losses=0.;seen=0
        for it,a in enumerate(range(0,len(fragments),batch//128)):
            blocks=fragments[a:a+batch//128]
            ix=(blocks[:,None]*128+np.arange(128)[None,:]).ravel()
            ix=ix[ix<n]
            q=torch.from_numpy(np.array(dd['q'][ix],np.float32)/128)
            ww=torch.from_numpy(weight[ix]);yy=torch.from_numpy(target[ix]);rr=torch.from_numpy(ref[ix])
            pp=rr+net(q) if kind=='teacher' else torch.from_numpy(base[ix])+torch.from_numpy(SCALE)*net(q)
            losses_by_target=(ww*((pp-yy).square()+.2*(pp-rr).square())).sum(0)/ww.sum(0).clamp_min(1e-6)/torch.from_numpy(denom)
            loss=losses_by_target.mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            ratio=min((updates+1)/40,1.)*(.1+.9*(1+math.cos(math.pi*updates/(epochs*chunks)))/2)
            for group in optimizer.param_groups:group['lr']=lr*ratio
            optimizer.step();updates+=1
            losses+=float(loss.detach())*len(ix);seen+=len(ix)
            with torch.no_grad():
                decay=min(.995,(1+updates)/(10+updates))
                for k,v in net.state_dict().items():ema[k].mul_(decay).add_(v,alpha=1-decay)
            if (it+1)%200==0:
                event('broad_training',kind=kind,epoch=epoch+1,batch=it+1,total_batches=chunks,
                    loss=losses/seen,seconds=round(time.perf_counter()-start,1))
        saved=dict(model=net.state_dict(),ema=ema,optimizer=optimizer.state_dict(),epoch=epoch+1,
            updates=updates,rng=torch.get_rng_state(),objective=obj)
        temp=checkpoint.with_suffix('.tmp.pt');torch.save(saved,temp);os.replace(temp,checkpoint)
        if epoch+1 in (2,6,12):torch.save(dict(ema=ema),RUN/f'{kind}_epoch{epoch+1}.pt')
        event('broad_epoch_complete',kind=kind,epoch=epoch+1,total_epochs=epochs,
            loss=losses/seen,seconds=round(time.perf_counter()-start,1))
        dd['q']._mmap.close();dd['q']=np.load(CACHE/'q.npy',mmap_mode='r')
    write(RUN/f'{kind}_complete.json',dict(rows=n,epochs=epochs,objective=obj,anchor=.2,
        fitting_labels_only=True,initialization='Zero correction' if kind=='teacher' else 'Confirmed42 neural head'))
    close(dd)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=('teacher','direct'),required=True)
    p.add_argument('--threads',type=int,default=4);args=p.parse_args()
    setup(args.threads);train(args.kind)
