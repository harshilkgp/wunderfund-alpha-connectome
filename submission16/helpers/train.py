"""Fit small conditional expert gates with source-balanced correlation targets."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submission16.helpers.core import *
from threadpoolctl import threadpool_limits
import math


def main():
    threadpool_limits(limits=1); torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.set_flush_denormal(True)
    data = {k: np.load(RUN/f'train_cache/{k}.npy', mmap_mode='r') for k in ('x','experts','base')}
    old = ROOT/'runs/v12_latent/train_cache'
    y = np.array(np.load(old/'y.npy', mmap_mode='r')[::2], np.float64)
    source = np.array(np.load(old/'weight.npy', mmap_mode='r')[::2], np.float64)
    base = np.array(data['base'], np.float64); n = len(y); batch = 4096; chunks = math.ceil(n/batch)
    targets = {}
    for index, objective in enumerate(('balanced','unmasked')):
        if (RUN/f'{objective}_complete.json').exists():
            targets[objective]=torch.load(RUN/f'{objective}_epoch_8.pt',map_location='cpu',weights_only=False)['affine_target']
            continue
        weight = np.ones(n)
        weight[163840:] = .25+.75*(source[163840:]>.5) if objective == 'balanced' else .35
        w = weight[:,None]*abs(y); total = w.sum(0)
        my = (w*y).sum(0)/total; vy = (w*(y-my)**2).sum(0)/total
        targets[objective] = []
        torch.manual_seed(162210+index); model = ConditionalHead(); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=3e-3)
        ema = {k:v.clone() for k,v in model.state_dict().items()}; keys = set(dict(model.named_parameters())); updates=0; start_epoch=0
        cp = RUN/f'{objective}_checkpoint.pt'
        if cp.exists():
            s = torch.load(cp, map_location='cpu', weights_only=False)
            model.load_state_dict(s['model']); ema=s['ema']; opt.load_state_dict(s['optimizer']); updates=s['updates']; start_epoch=s['next_epoch']; torch.set_rng_state(s['rng']);targets[objective]=s['affine_target']
        def state(epoch):
            return dict(model=model.state_dict(), ema=ema, optimizer=opt.state_dict(), next_epoch=epoch+1, updates=updates, rng=torch.get_rng_state(), objective=objective, rows=n, affine_target=targets[objective])
        start=time.perf_counter(); model.train()
        for epoch in range(start_epoch,8):
            # Full-fit moments are refreshed once per epoch. At the current
            # deterministic model this surrogate has exactly the gradient of
            # negative mean global WP, including prediction clipping. It avoids
            # noisy, biased Pearson ratios calculated separately in small batches.
            model.eval(); pp=np.empty((n,2),np.float64)
            with torch.no_grad():
                for a in range(0,n,batch):
                    b=min(a+batch,n)
                    xx=torch.from_numpy(np.array(data['x'][a:b]));ee=torch.from_numpy(np.array(data['experts'][a:b]));bb=torch.from_numpy(np.array(data['base'][a:b]))
                    pp[a:b]=model(xx,ee,bb).clamp(-2,2).numpy()
            mp=(w*pp).sum(0)/total;vp=(w*(pp-mp)**2).sum(0)/total
            covariance=(w*(y-my)*(pp-mp)).sum(0)/total
            rho=covariance/np.sqrt(vy*vp);beta=vp/covariance;bias=mp-beta*my
            assert np.all(beta>0) and np.isfinite(beta).all()
            pseudo=y*beta+bias
            denominator=torch.from_numpy(np.maximum(2*beta*(total/n)*np.sqrt(vy*vp),1e-6).astype(np.float32))
            targets[objective].append(dict(epoch=epoch+1,beta=beta.tolist(),bias=bias.tolist(),fit_correlation=rho.tolist()))
            model.train()
            loss_sum=0.; rows_done=0
            for chunk in np.random.default_rng(162220+epoch+index*100).permutation(chunks):
                a=int(chunk)*batch; b=min(a+batch,n)
                xx=torch.from_numpy(np.array(data['x'][a:b])); ee=torch.from_numpy(np.array(data['experts'][a:b])); bb=torch.from_numpy(np.array(data['base'][a:b]))
                tt=torch.from_numpy(pseudo[a:b].astype(np.float32)); ww=torch.from_numpy(w[a:b].astype(np.float32))
                pred=model(xx,ee,bb)
                loss=(ww*((pred.clamp(-2,2)-tt).square()+.025*(pred-bb).square())/denominator).mean(); assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True); loss.backward(); grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5)); assert np.isfinite(grad)
                ratio=min((updates+1)/20,1)*(.1+.9*(1+math.cos(math.pi*updates/(8*chunks)))/2)
                opt.param_groups[0]['lr']=3e-4*ratio; opt.step(); updates+=1
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for key,v in model.state_dict().items():
                        if key in keys: ema[key].mul_(decay).add_(v,alpha=1-decay)
                loss_sum+=float(loss.detach())*(b-a); rows_done+=b-a
            s=state(epoch); save(RUN/f'{objective}_epoch_{epoch+1}.pt',s); save(cp,s)
            event('conditional_training', objective=objective, epoch=epoch+1, epochs=8, updates=updates, loss=loss_sum/rows_done, seconds=round(time.perf_counter()-start,1))
        (RUN/f'{objective}_complete.json').write_text(json.dumps(dict(rows=n,epochs=8,updates=updates),indent=2))
    (RUN/'training_complete.json').write_text(json.dumps(dict(rows=n,epochs_per_objective=8,objectives=['balanced','unmasked'],targets=targets,mask_is_input=False),indent=2))
    event('conditional_training_complete', rows=n)


if __name__ == '__main__': main()
