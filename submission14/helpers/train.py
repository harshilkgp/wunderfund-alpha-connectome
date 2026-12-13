"""Fit fast nonlinear memory/current interactions with a fixed public9 prior."""
from core import *
from threadpoolctl import threadpool_limits
import math


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    data={name:np.load(OLD/'train_cache'/f'{name}.npy',mmap_mode='r')[::2] for name in ('y','base','weight')}
    data['x']=np.load(RUN/'train_cache/x.npy',mmap_mode='r');n=len(data['x']);assert n==644096
    y=np.array(data['y'],np.float64);base=np.array(data['base'],np.float64);source=np.array(data['weight'],np.float64)
    source[:163840]=.25;source[163840:]=.25+.75*(source[163840:]>.5);w=source[:,None]*abs(y);total=w.sum(0)
    my=(w*y).sum(0)/total;mp=(w*base).sum(0)/total;vy=(w*(y-my)**2).sum(0)/total;vp=(w*(base-mp)**2).sum(0)/total
    rho=(w*(y-my)*(base-mp)).sum(0)/total/np.sqrt(vy*vp);beta=np.sqrt(vp/vy)/rho;bias=mp-beta*my
    orthogonal=dict(beta=beta.tolist(),bias=bias.tolist(),initial_weighted_correlation=rho.tolist(),
      rule='Affine target gives the exact global weighted-correlation gradient direction at fixed public9 predictions; no selection/audit statistics')
    (RUN/'orthogonal_target.json').write_text(json.dumps(orthogonal,indent=2));batch=4096;chunks=math.ceil(n/batch)
    for objindex,objective in enumerate(('mse','orthogonal')):
        if (RUN/f'{objective}_complete.json').exists():continue
        torch.manual_seed(142210+objindex);model=Head();optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-3)
        ema={k:v.clone() for k,v in model.state_dict().items()};keys=set(dict(model.named_parameters()));start_epoch=0;updates=0
        checkpoint=RUN/f'{objective}_checkpoint.pt'
        if checkpoint.exists():
            s=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(s['model']);ema=s['ema'];optimizer.load_state_dict(s['optimizer']);start_epoch=s['next_epoch'];updates=s['updates'];torch.set_rng_state(s['rng'])
        pseudo=y if objective=='mse' else y*beta+bias
        denominator=torch.from_numpy(np.maximum((w*pseudo*pseudo).mean(0),1e-5).astype(np.float32));start=time.perf_counter();model.train()
        def state(epoch):return dict(model=model.state_dict(),ema=ema,optimizer=optimizer.state_dict(),next_epoch=epoch+1,updates=updates,rng=torch.get_rng_state(),objective=objective,rows=n,architecture='Everyrow current568->32, memory96->16, lowrank product16, mixed64->16->2 andlinear664->2; residual public9 prior')
        for epoch in range(start_epoch,8):
            for chunk in np.random.default_rng(142220+epoch+objindex*100).permutation(chunks):
                a=int(chunk)*batch;b=min(a+batch,n);xx=torch.from_numpy(np.array(data['x'][a:b]));bb=torch.from_numpy(np.array(data['base'][a:b]));tt=torch.from_numpy(pseudo[a:b].astype(np.float32));ww=torch.from_numpy(w[a:b].astype(np.float32))
                p=model(xx,bb);loss=(ww*((p-tt).square()+.01*(p-bb).square())/denominator).mean();assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5));assert np.isfinite(grad)
                ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/(8*chunks)))/2);optimizer.param_groups[0]['lr']=5e-4*ratio;optimizer.step();updates+=1
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for key,v in model.state_dict().items():
                        if key in keys:ema[key].mul_(decay).add_(v,alpha=1-decay)
            s=state(epoch);save(RUN/f'{objective}_epoch_{epoch+1}.pt',s);save(checkpoint,s);event('fast_head_training',objective=objective,epoch=epoch+1,total_epochs=8,updates=updates,last_loss=float(loss.detach()),seconds=round(time.perf_counter()-start,1))
        (RUN/f'{objective}_complete.json').write_text(json.dumps(dict(rows=n,epochs=8,updates=updates,objective=objective),indent=2))
    (RUN/'training_complete.json').write_text(json.dumps(dict(rows=n,heads=2,epochs_per_head=8,source_weights='0.25original;0.25+0.75mask validfit',mask_is_input=False),indent=2));event('fast_head_training_complete',rows=n)


if __name__=='__main__':main()
