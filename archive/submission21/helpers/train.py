"""Train one new original-only and one lightly adapted quadratic head."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import *
from threadpoolctl import threadpool_limits
import math
from torch.nn import functional as F
from submission21.helpers.propensity import main as fit_propensity
import argparse,subprocess


def main(family_filter=None):
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    import psutil
    process=psutil.Process();allowed=process.cpu_affinity()
    requested=(2,4) if family_filter=='quadratic' else (6,8) if family_filter=='distribution' else (2,4,6,8)
    cores=[v for v in requested if v in allowed]
    if len(cores)==len(requested):process.cpu_affinity(cores)
    plan=json.loads((RUN/'cache_plan.json').read_text())
    assert json.loads((RUN/'cache_complete.json').read_text())['fingerprint']==plan['fingerprint']
    data={name:np.load(RUN/f'train_cache/{name}.npy',mmap_mode='r') for name in ('x','y','scored')}
    original=plan['original_fit_rows'];fit=plan['fit_rows']
    yy=np.array(data['y'][:fit],copy=True);mask=np.array(data['scored'][:fit],copy=True)
    denom=torch.from_numpy(np.maximum((abs(yy[:original])*yy[:original]**2).mean(0),1e-5))
    batch=8192;epochs=8
    propensity=fit_propensity()
    sources=('original','balanced','focused') if propensity['enabled'] else ('original','balanced')
    objectives=[(family,obj) for family in ('quadratic','distribution') for obj in sources]
    if family_filter is None:
        # Independent model families share only read-only input mappings.
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        workers=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--family',family],
                                 cwd=ROOT,creationflags=flags) for family in ('quadratic','distribution')]
        codes=[p.wait() for p in workers]
        assert codes==[0,0],codes
        for family,obj in objectives:assert (RUN/f'{family}_{obj}_complete.json').exists()
        (RUN/'training_complete.json').write_text(json.dumps(dict(
            families=['quadratic','distribution'],objectives=list(sources),epochs_per_head=8,
            original_sequences=plan['original_fit_sequences'],original_rows=original,
            valid_fit_sequences=469,valid_fit_rows=plan['valid_fit_rows'],
            source_weights='original-only; or original1/valid .25+.75mask; or training-only causal propensity weighting if held-sequence AUC>=.75',
            scoring_mask_is_input=False,holdout_rows_fitted=0,validation_selection_or_audit_rows_fitted=0),indent=2))
        event('broad_head_training_complete',original_sequences=plan['original_fit_sequences'])
        return
    for oi,(family,objective) in enumerate(objectives):
        if family!=family_filter:continue
        label=family+'_'+objective
        if (RUN/f'{label}_complete.json').exists():continue
        n=original if objective=='original' else fit
        rowsource=np.ones(n,np.float32)
        if objective=='balanced':rowsource[original:]=.25+.75*mask[original:n]
        if objective=='focused':rowsource=np.array(np.load(RUN/'focused_weights.npy'),copy=True)
        torch.manual_seed(210232+oi);model=make_net(family)
        params=[dict(params=list(model.project.parameters())+list(model.readout.parameters()),weight_decay=.01)]
        if family=='quadratic':params.append(dict(params=model.skip.parameters(),weight_decay=.001))
        opt=torch.optim.AdamW(params,lr=.002)
        ema={k:v.clone() for k,v in model.state_dict().items()}
        keys=set(dict(model.named_parameters()));updates=0;start_epoch=0
        checkpoint=RUN/f'{label}_checkpoint.pt'
        if checkpoint.exists():
            s=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert s['fingerprint']==plan['fingerprint'] and s['rows']==n
            model.load_state_dict(s['model']);ema=s['ema'];opt.load_state_dict(s['optimizer'])
            updates=s['updates'];start_epoch=s['next_epoch'];torch.set_rng_state(s['rng'])
        chunks=math.ceil(n/batch);start=time.perf_counter();model.train()
        for epoch in range(start_epoch,epochs):
            loss_sum=0.;mass=0
            for ci in np.random.default_rng(210240+oi*100+epoch).permutation(chunks):
                a=int(ci)*batch;b=min(a+batch,n)
                xx=torch.from_numpy(np.array(data['x'][a:b],np.float32))
                target=torch.from_numpy(yy[a:b]);ww=torch.from_numpy(rowsource[a:b,None])*target.abs()
                if family=='quadratic':
                    pred=model(xx)
                    loss=(ww*(pred-target).square()/denom).mean()
                else:
                    logp=F.log_softmax(model.logits(xx),dim=-1)
                    position=(target+2)*2
                    lower=position.long().clamp(0,7);fraction=position-lower
                    ce=-(1-fraction)*logp.gather(-1,lower[...,None]).squeeze(-1)
                    ce-=fraction*logp.gather(-1,(lower+1)[...,None]).squeeze(-1)
                    loss=(ww*ce).mean()
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5))
                assert np.isfinite(grad)
                ratio=min((updates+1)/20,1)*(.15+.85*(1+math.cos(math.pi*updates/(epochs*chunks)))/2)
                for group in opt.param_groups:group['lr']=.002*ratio
                opt.step();updates+=1
                with torch.no_grad():
                    decay=min(.99,(1+updates)/(10+updates))
                    for key,v in model.state_dict().items():
                        if key in keys:ema[key].mul_(decay).add_(v,alpha=1-decay)
                loss_sum+=float(loss.detach())*(b-a);mass+=b-a
            s=dict(model=model.state_dict(),ema=ema,optimizer=opt.state_dict(),updates=updates,
                   next_epoch=epoch+1,rng=torch.get_rng_state(),rows=n,fingerprint=plan['fingerprint'],
                   objective=objective,family=family,architecture='664->24tanh->signed/squared48; regression pluslinear or2x9categorylogits')
            save(RUN/f'{label}_epoch_{epoch+1}.pt',s);save(checkpoint,s)
            event('broad_head_training',family=family,objective=objective,epoch=epoch+1,total_epochs=epochs,
                  updates=updates,rows_per_pass=n,weighted_loss=loss_sum/max(mass,1),
                  seconds=round(time.perf_counter()-start,1))
        (RUN/f'{label}_complete.json').write_text(json.dumps(dict(rows=n,epochs=epochs,updates=updates),indent=2))
    event('broad_head_family_complete',family=family_filter)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['quadratic','distribution'])
    main(parser.parse_args().family)
