"""Regress a larger fit-only teacher into the unchanged 64-unit architecture."""
from common import *


def targets():
    path=RUN/'teacher_fit_predictions.npy'
    if path.exists() and (RUN/'teacher_fit_complete.json').exists():
        return np.load(path,mmap_mode='r')
    selection=json.loads((RUN/'initial_selection.json').read_text())['choices']['teacher']
    if selection is None:
        event('distillation_skipped',reason='Teacher did not improve selection within unmasked floor')
        return None
    option=selection['option']
    net=Teacher();net.load_state_dict(torch.load(RUN/(option['key']+'.pt'),map_location='cpu',weights_only=False)['ema']);net.eval()
    dd=data();n=len(dd['q'])
    out=np.lib.format.open_memmap(path,mode='w+',shape=(n,2),dtype=np.float32)
    start=time.perf_counter()
    with torch.no_grad():
        for a in range(0,n,8192):
            b=min(a+8192,n)
            q=torch.from_numpy(np.array(dd['q'][a:b],np.float32)/128)
            out[a:b]=dd['reference'][a:b]+np.float32(option['blend'])*net(q).numpy()
            if (a//8192+1)%32==0 or b==n:
                out.flush()
                event('teacher_fit_targets',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
    out.flush();out._mmap.close();close(dd)
    write(RUN/'teacher_fit_complete.json',dict(rows=n,teacher=selection,selection_or_audit_training_rows=False))
    return np.load(path,mmap_mode='r')


def train(teacher):
    if (RUN/'distilled_complete.json').exists():return
    torch.manual_seed(480728)
    dd=data();n=len(dd['q']);ref=np.array(dd['reference']);base=np.array(dd['fixed'])
    y=np.clip(np.array(dd['y']),-2,2);source=np.array(dd['source'])
    residual,weight,obj=objective(y,ref,source)
    hard=ref+residual
    target=.8*np.array(teacher)+.2*hard
    denom=np.maximum((weight*(target-ref)**2).sum(0)/np.maximum(weight.sum(0),1e-6),.025).astype(np.float32)
    net=parent();net.dropout.p=.1;net.train()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00008,weight_decay=.01)
    ema={k:v.clone() for k,v in net.state_dict().items()}
    path=RUN/'distilled_checkpoint.pt';first=0;updates=0;epochs=8;batch=2048;chunks=math.ceil(n/batch)
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=False)
        net.load_state_dict(saved['model']);ema=saved['ema'];optimizer.load_state_dict(saved['optimizer'])
        first=saved['epoch'];updates=saved['updates'];torch.set_rng_state(saved['rng'])
    start=time.perf_counter()
    for epoch in range(first,epochs):
        fragments=np.random.default_rng(480731+epoch).permutation(math.ceil(n/128))
        losses=0.;seen=0
        for it,a in enumerate(range(0,len(fragments),batch//128)):
            blocks=fragments[a:a+batch//128]
            ix=(blocks[:,None]*128+np.arange(128)[None,:]).ravel();ix=ix[ix<n]
            q=torch.from_numpy(np.array(dd['q'][ix],np.float32)/128)
            ww=torch.from_numpy(weight[ix]);tt=torch.from_numpy(target[ix]);rr=torch.from_numpy(ref[ix])
            pp=torch.from_numpy(base[ix])+torch.from_numpy(SCALE)*net(q)
            loss=((ww*((pp-tt).square()+.1*(pp-rr).square())).sum(0)/ww.sum(0).clamp_min(1e-6)/torch.from_numpy(denom)).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            lr=.00008*min((updates+1)/40,1.)*(.1+.9*(1+math.cos(math.pi*updates/(epochs*chunks)))/2)
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.step();updates+=1;losses+=float(loss.detach())*len(ix);seen+=len(ix)
            with torch.no_grad():
                decay=min(.995,(1+updates)/(10+updates))
                for k,v in net.state_dict().items():ema[k].mul_(decay).add_(v,alpha=1-decay)
            if (it+1)%200==0:
                event('distillation_training',epoch=epoch+1,batch=it+1,total_batches=chunks,loss=losses/seen,
                    seconds=round(time.perf_counter()-start,1))
        saved=dict(model=net.state_dict(),ema=ema,optimizer=optimizer.state_dict(),epoch=epoch+1,updates=updates,rng=torch.get_rng_state())
        tmp=path.with_suffix('.tmp.pt');torch.save(saved,tmp);os.replace(tmp,path)
        if epoch+1 in (2,4,8):torch.save(dict(ema=ema),RUN/f'distilled_epoch{epoch+1}.pt')
        event('distillation_epoch_complete',epoch=epoch+1,total_epochs=epochs,loss=losses/seen,seconds=round(time.perf_counter()-start,1))
        dd['q']._mmap.close();dd['q']=np.load(CACHE/'q.npy',mmap_mode='r')
    write(RUN/'distilled_complete.json',dict(rows=n,epochs=8,teacher_weight=.8,supervised_weight=.2,anchor=.1,
        teacher=json.loads((RUN/'teacher_fit_complete.json').read_text())['teacher'],fitting_labels_only=True,objective=obj))
    close(dd)


if __name__=='__main__':
    setup(4)
    tt=targets()
    if tt is not None:
        train(tt);tt._mmap.close()
