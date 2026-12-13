"""Correlation-gradient residuals, with entire fitting-population moments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from threadpoolctl import threadpool_limits
import math,psutil


def main():
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (2,4,6,8) if v in allowed]
    if len(cores)==4:p.cpu_affinity(cores)
    plan=json.loads((RUN/'cache_plan.json').read_text())
    assert (RUN/'fit_cache_complete.json').exists() or (RUN/'cache_complete.json').exists()
    from submission22.helpers.linear_fit import main as fit_linear
    fit_linear();threadpool_limits(1);torch.set_num_threads(2)
    q=np.load(DATA/'train_cache/x.npy',mmap_mode='r');hidden=np.load(RUN/'train_cache/hidden.npy',mmap_mode='r')
    teacher=np.load(RUN/'train_cache/base.npy',mmap_mode='r');targets=np.load(DATA/'train_cache/y.npy',mmap_mode='r')
    original=plan['original_fit_rows'];fit=plan['fit_rows'];batch=8192;epochs=4
    for oi,obj in enumerate(('original','focused')):
        if (RUN/f'{obj}_complete.json').exists():continue
        n=original if obj=='original' else fit
        source=np.ones(n,np.float64) if obj=='original' else np.array(np.load(DATA/'focused_weights.npy'),np.float64)
        y=np.array(targets[:n],np.float64);base=np.array(teacher[:n],np.float64);clipped=np.clip(base,-2,2)
        w=source[:,None]*abs(y);mass=w.sum(0);my=(w*y).sum(0)/mass;mp=(w*clipped).sum(0)/mass
        vp=(w*(clipped-mp)**2).sum(0)/mass;cov=(w*(clipped-mp)*(y-my)).sum(0)/mass
        beta=vp/cov;bias=mp-beta*my;assert np.isfinite(beta).all() and (beta>0).all() and (beta<10).all()
        pseudo=(y*beta+bias).astype(np.float32);active=(abs(base)<2).astype(np.float32)
        denom=torch.from_numpy(np.maximum((w*active*pseudo**2).mean(0),1e-5).astype(np.float32))
        (RUN/f'{obj}_gradient_target.json').write_text(json.dumps(dict(beta=beta.tolist(),bias=bias.tolist(),
            source_rows=n,clipping_active_fraction=active.mean(0).tolist(),
            method='Affine target from fixed clipped-parent full-population WP moments; fixed unclipped-parent rows in main loss; .02delta anchor'),indent=2))
        torch.manual_seed(220231+oi);model=Head();opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.001)
        ema={k:v.clone() for k,v in model.state_dict().items()};keys=set(dict(model.named_parameters()))
        start_epoch=0;updates=0;cp=RUN/f'{obj}_checkpoint.pt'
        if cp.exists():
            s=torch.load(cp,map_location='cpu',weights_only=False);assert s['rows']==n
            model.load_state_dict(s['model']);ema=s['ema'];opt.load_state_dict(s['optimizer'])
            start_epoch=s['next_epoch'];updates=s['updates'];torch.set_rng_state(s['rng'])
        start=time.perf_counter();chunks=math.ceil(n/batch);model.train()
        for epoch in range(start_epoch,epochs):
            loss_sum=0.;count=0
            for bi,ci in enumerate(np.random.default_rng(220240+oi*100+epoch).permutation(chunks)):
                a=int(ci)*batch;b=min(a+batch,n)
                f=pack(np.array(q[a:b],np.float32),np.array(hidden[a:b],np.float32),np.array(teacher[a:b],np.float32))
                xx=torch.from_numpy(f);bb=torch.from_numpy(base[a:b].astype(np.float32))
                yy=torch.from_numpy(pseudo[a:b]);ww=torch.from_numpy(w[a:b].astype(np.float32));aa=torch.from_numpy(active[a:b])
                delta=model(xx);loss=(ww*(aa*(bb+delta-yy).square()+.02*delta.square())/denom).mean()
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5));assert np.isfinite(grad)
                ratio=min((updates+1)/20,1)*(.15+.85*(1+math.cos(math.pi*updates/(epochs*chunks)))/2)
                for group in opt.param_groups:group['lr']=5e-4*ratio
                opt.step();updates+=1
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for key,v in model.state_dict().items():
                        if key in keys:ema[key].mul_(decay).add_(v,alpha=1-decay)
                loss_sum+=float(loss.detach())*(b-a);count+=b-a
                if (bi+1)%32==0:
                    q._mmap.close();hidden._mmap.close()
                    q=np.load(DATA/'train_cache/x.npy',mmap_mode='r')
                    hidden=np.load(RUN/'train_cache/hidden.npy',mmap_mode='r')
            s=dict(model=model.state_dict(),ema=ema,optimizer=opt.state_dict(),rows=n,updates=updates,
                   next_epoch=epoch+1,rng=torch.get_rng_state(),source=obj)
            save(RUN/f'{obj}_epoch_{epoch+1}.pt',s);save(cp,s)
            event('state_residual_training',objective=obj,epoch=epoch+1,total_epochs=epochs,rows_per_pass=n,
                  weighted_loss=loss_sum/max(count,1),seconds=round(time.perf_counter()-start,1))
        (RUN/f'{obj}_complete.json').write_text(json.dumps(dict(rows=n,epochs=epochs,updates=updates),indent=2))
    (RUN/'training_complete.json').write_text(json.dumps(dict(original_fit_sequences=9546,original_rows=original,
        validation_fit_sequences=469,validation_fit_rows=plan['valid_fit_rows'],sources=['original','focused'],
        epochs_per_head=4,architecture='922->16tanh->signed/squared32->2 pluslinear922->2 residual at frozen14; also6analytic linear fits',
        families=['analytic_linear','rank16_neural'],analytic_ridge_grid=[.0001,.001,.01],
        target_rule='Full-population clipped-correlation gradient surrogate with parent-tail mask and .02residual anchor',
        inference_mask_input=False,holdout_labels_fitted=False),indent=2));event('state_residual_training_complete')


if __name__=='__main__':main()
