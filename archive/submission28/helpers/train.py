"""Compare decoder adaptation with differentiable last-memory-layer adaptation."""
from core import *
from threadpoolctl import threadpool_limits
import psutil,argparse,math


def read(record):
    with np.load(CACHE/f"{record['source']}_{record['group']:05d}.npz") as z:
        return {k:torch.from_numpy(z[k].copy()) for k in z.files}


def statistics(records,pilot=False):
    path=RUN/('pilot_statistics.npz' if pilot else 'fit_statistics.npz')
    if path.exists():
        with np.load(path) as z:return {k:z[k] for k in z.files}
    m=np.zeros((2,6));denom=np.zeros(2);rows=0;source_sum=0.
    for i,r in enumerate(records):
        with np.load(CACHE/f"{r['source']}_{r['group']:05d}.npz") as z:
            y=z['y'].astype(np.float64);p=np.clip(z['teacher'],-2,2).astype(np.float64)
            w=z['source'].astype(np.float64)[:,None]*abs(y)
            m+=np.stack((w.sum(0),(w*y).sum(0),(w*y*y).sum(0),(w*p).sum(0),(w*p*p).sum(0),(w*y*p).sum(0)),axis=-1)
            rows+=len(y);source_sum+=float(z['source'].sum())
        if (i+1)%256==0:event('memory_adapt_fit_statistics',groups=i+1,total=len(records))
    w,wy,wyy,wp,wpp,wyp=m.T
    my=wy/w;mp=wp/w;vp=wpp/w-mp**2;cov=wyp/w-my*mp
    beta=vp/cov;bias=mp-beta*my
    residual=np.zeros(2)
    for r in records:
        with np.load(CACHE/f"{r['source']}_{r['group']:05d}.npz") as z:
            y=z['y'].astype(np.float64);p=z['teacher'].astype(np.float64)
            delta=y*beta+bias-p;ww=z['source'][:,None]*abs(y)
            residual+=(ww*delta**2).sum(0)
    result=dict(beta=beta.astype(np.float32),bias=bias.astype(np.float32),
                denom=np.maximum(residual/rows,1e-4).astype(np.float32),rows=np.asarray(rows),
                mean_rows=np.asarray(rows/len(records)),moments=m)
    np.savez(path,**result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--mode',choices=('all','readout','memory','temporal','dynamics'),default='all')
    parser.add_argument('--cores',default='')
    args=parser.parse_args();threadpool_limits(1);torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();requested=tuple(map(int,args.cores.split(','))) if args.cores else (0,2,4,6,8,10)
    p.cpu_affinity([v for v in requested if v in p.cpu_affinity()])
    plan=json.loads((RUN/'cache_plan.json').read_text());records=plan['records']
    if args.pilot:records=[r for r in records if (CACHE/f"{r['source']}_{r['group']:05d}.npz").exists()][:16]
    else:assert (RUN/'cache_complete.json').exists()
    assert records
    stats=statistics(records,args.pilot)
    beta=torch.from_numpy(stats['beta']);bias=torch.from_numpy(stats['bias']);denom=torch.from_numpy(stats['denom'])
    probe=read(records[0]);net=Adapter();net.eval()
    with torch.no_grad():
        expected=probe['teacher'];actual=net(probe);error=float((actual-expected).abs().max())
        assert error<4e-6,error
    (RUN/'initial_parity.json').write_text(json.dumps(dict(rows=len(expected),max_error=error),indent=2))
    batch=4;epochs=1 if args.pilot else args.epochs
    modes=('readout','memory','temporal','dynamics') if args.mode=='all' else (args.mode,)
    for mode in modes:
        prefix=('pilot_' if args.pilot else '')+mode
        if (RUN/f'{prefix}_complete.json').exists():continue
        torch.manual_seed(280627);net=Adapter(mode);net.train()
        decoder=[p for name,p in net.named_parameters() if p.requires_grad and not name.startswith(('block.','norm.'))]
        memory=[p for name,p in net.named_parameters() if p.requires_grad and name.startswith(('block.','norm.'))]
        groups=[]
        if decoder:groups.append(dict(params=decoder,lr=3e-5,weight_decay=1e-3,base_lr=3e-5))
        if memory:
            lr=1e-4 if mode in ('temporal','dynamics') else 1e-5
            if mode=='dynamics':
                time_parameters=[p for name,p in net.named_parameters() if p.requires_grad and any(v in name for v in ('log_dt','log_decay','frequency'))]
                time_ids={id(p) for p in time_parameters}
                groups.append(dict(params=[p for p in memory if id(p) not in time_ids],lr=lr,weight_decay=0.,base_lr=lr))
                groups.append(dict(params=time_parameters,lr=1e-5,weight_decay=0.,base_lr=1e-5))
            else:groups.append(dict(params=memory,lr=lr,weight_decay=0.,base_lr=lr))
        opt=torch.optim.AdamW(groups);ema={k:v.clone() for k,v in net.state_dict().items()}
        trainable_names={k for k,v in net.named_parameters() if v.requires_grad}
        updates=0;start_epoch=0;checkpoint=RUN/f'{prefix}_checkpoint.pt'
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            net.load_state_dict(state['model']);ema=state['ema'];opt.load_state_dict(state['optimizer'])
            updates=state['updates'];start_epoch=state['next_epoch'];torch.set_rng_state(state['rng'])
        start=time.perf_counter();planned=math.ceil(len(records)/batch)*epochs
        for epoch in range(start_epoch,epochs):
            order=np.random.default_rng(280630+epoch).permutation(len(records));total_loss=0.;seen=0
            for a in range(0,len(order),batch):
                items=[read(records[int(i)]) for i in order[a:a+batch]]
                y=torch.cat([d['y'] for d in items]);teacher=torch.cat([d['teacher'] for d in items]);source=torch.cat([d['source'] for d in items])
                active=(teacher.abs()<2).float();target=active/(active+.02)*(y*beta+bias-teacher)
                w=source[:,None]*y.abs()*(active+.02)
                pred=net.batch(items);change=pred-teacher
                loss=(w*((change-target).square()+.1*change.square())/denom).sum()/(2*len(items)*float(stats['mean_rows']))
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5))
                assert np.isfinite(grad)
                ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/planned))/2)
                for gi,group in enumerate(opt.param_groups):
                    default=3e-5 if gi==0 and mode not in ('temporal','dynamics') else (1e-4 if mode in ('temporal','dynamics') else 1e-5)
                    group['lr']=group.get('base_lr',default)*ratio
                opt.step();updates+=1;seen+=len(items);total_loss+=float(loss.detach())*len(items)
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for k,v in net.state_dict().items():
                        if k in trainable_names:ema[k].mul_(decay).add_(v,alpha=1-decay)
                        else:ema[k].copy_(v)
                if updates%32==0 or seen==len(records):event('memory_adapt_training',mode=mode,epoch=epoch+1,total_epochs=epochs,sequences=seen,total=len(records),loss=total_loss/seen,seconds=round(time.perf_counter()-start,1))
            state=dict(model=net.state_dict(),ema=ema,optimizer=opt.state_dict(),updates=updates,next_epoch=epoch+1,
                       rng=torch.get_rng_state(),mode=mode,epochs=epochs,records=len(records),stats={k:v.tolist() for k,v in stats.items()})
            tmp=checkpoint.with_suffix('.tmp.pt');torch.save(state,tmp);atomic_replace(tmp,checkpoint)
            torch.save(state,RUN/f'{prefix}_epoch_{epoch+1}.pt')
        result=dict(mode=mode,epochs=epochs,sequences=len(records),updates=updates,seconds=time.perf_counter()-start,
                    first_three_memory_blocks_frozen=True,memory_timescales_frozen=mode!='dynamics',architecture_unchanged=True)
        (RUN/f'{prefix}_complete.json').write_text(json.dumps(result,indent=2));event('memory_adapt_family_complete',**result)


if __name__=='__main__':main()
