"""Fit existing primary CNN parameters against the confirmed-model residual."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission29.helpers.core import *
from threadpoolctl import threadpool_limits
import psutil,argparse,math


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
    threadpool_limits(1);torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    records=json.loads((BASE/'cache_plan.json').read_text())['records']
    if args.pilot:records=[r for r in records if (CACHE/f"{r['source']}_{r['group']:05d}.npz").exists()][:16]
    else:assert (RUN/'cache_complete.json').exists()
    with np.load(BASE/'fit_statistics.npz') as z:stats={k:z[k] for k in z.files}
    beta=torch.from_numpy(stats['beta']);bias=torch.from_numpy(stats['bias']);denom=torch.from_numpy(stats['denom'])
    d=read(records[0]);net=Adapter();net.eval()
    with torch.no_grad():error=float((net.batch([d])-d['teacher']).abs().max())
    assert error<4e-6,error
    (RUN/'initial_parity.json').write_text(json.dumps(dict(rows=len(d['teacher']),max_error=error),indent=2))
    epochs=1 if args.pilot else 3;batch=4
    for mode in ('backbone','joint'):
        prefix=('pilot_' if args.pilot else '')+mode
        if (RUN/f'{prefix}_complete.json').exists():continue
        torch.manual_seed(290624);net=Adapter(mode);net.train()
        backbone=[p for name,p in net.named_parameters() if p.requires_grad and not name.startswith('decoder.')]
        decoder=[p for name,p in net.named_parameters() if p.requires_grad and name.startswith('decoder.')]
        groups=[dict(params=backbone,lr=5e-5,base_lr=5e-5,weight_decay=1e-3)]
        if decoder:groups.append(dict(params=decoder,lr=3e-5,base_lr=3e-5,weight_decay=1e-3))
        opt=torch.optim.AdamW(groups);ema={k:v.clone() for k,v in net.state_dict().items()};trainable={k for k,v in net.named_parameters() if v.requires_grad}
        checkpoint=RUN/f'{prefix}_checkpoint.pt';updates=0;start_epoch=0
        if checkpoint.exists():
            s=torch.load(checkpoint,map_location='cpu',weights_only=False)
            net.load_state_dict(s['model']);ema=s['ema'];opt.load_state_dict(s['optimizer']);updates=s['updates'];start_epoch=s['next_epoch'];torch.set_rng_state(s['rng'])
        planned=math.ceil(len(records)/batch)*epochs;start=time.perf_counter()
        for epoch in range(start_epoch,epochs):
            order=np.random.default_rng(290630+epoch).permutation(len(records));seen=0;sumloss=0.
            for a in range(0,len(order),batch):
                items=[read(records[int(i)]) for i in order[a:a+batch]]
                y=torch.cat([d['y'] for d in items]);teacher=torch.cat([d['teacher'] for d in items]);source=torch.cat([d['source'] for d in items])
                active=(teacher.abs()<2).float();target=active/(active+.02)*(y*beta+bias-teacher);w=source[:,None]*y.abs()*(active+.02)
                pred=net.batch(items);delta=pred-teacher
                loss=(w*((delta-target).square()+.1*delta.square())/denom).sum()/(2*len(items)*float(stats['mean_rows']))
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5));assert np.isfinite(grad)
                ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/planned))*.5)
                for group in opt.param_groups:group['lr']=group['base_lr']*ratio
                opt.step();updates+=1;seen+=len(items);sumloss+=float(loss.detach())*len(items)
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for k,v in net.state_dict().items():
                        if k in trainable:ema[k].mul_(decay).add_(v,alpha=1-decay)
                        else:ema[k].copy_(v)
                if updates%64==0 or seen==len(records):event('cnn_adapt_training',mode=mode,epoch=epoch+1,total_epochs=epochs,sequences=seen,total=len(records),loss=sumloss/seen,seconds=round(time.perf_counter()-start,1))
            s=dict(model=net.state_dict(),ema=ema,optimizer=opt.state_dict(),updates=updates,next_epoch=epoch+1,rng=torch.get_rng_state(),mode=mode,epochs=epochs)
            tmp=checkpoint.with_suffix('.tmp.pt');torch.save(s,tmp);atomic_replace(tmp,checkpoint);torch.save(s,RUN/f'{prefix}_epoch_{epoch+1}.pt')
        result=dict(mode=mode,epochs=epochs,sequences=len(records),updates=updates,seconds=time.perf_counter()-start,first_five_cnn_blocks_frozen=True,architecture_unchanged=True)
        (RUN/f'{prefix}_complete.json').write_text(json.dumps(result,indent=2));event('cnn_adapt_family_complete',**result)


if __name__=='__main__':main()
