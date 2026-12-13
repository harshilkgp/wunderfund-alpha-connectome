"""Fit38parameters against the exact full global clipped metric; no minibatch ratios."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission17.helpers.core import *
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(limits=1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    if (RUN/'training_complete.json').exists():return
    old=ROOT/'runs/v12_latent/train_cache';new=ROOT/'runs/v16_conditional/train_cache'
    x=np.load(new/'x.npy',mmap_mode='r');experts=np.load(new/'experts.npy',mmap_mode='r');base=np.array(np.load(new/'base.npy',mmap_mode='r'),np.float64)
    basis=np.column_stack((x[:,432:448],experts[:,4:6])).astype(np.float64);n=len(basis)
    mean=basis[:163840].mean(0);std=np.maximum(basis[:163840].std(0),.1);z=(basis-mean)/std
    y=np.array(np.load(old/'y.npy',mmap_mode='r')[::2],np.float64);source=np.array(np.load(old/'weight.npy',mmap_mode='r')[::2],np.float64)
    checkpoint=torch.load(ROOT/'runs/v11_joint/epoch_4.pt',map_location='cpu',weights_only=False)
    joint=JointNet();joint.load_state_dict({k:.5*checkpoint['initial'][k]+.5*checkpoint['model'][k] for k in checkpoint['model']});joint.eval();w=numpy_head(joint)
    prior=np.empty((n,2),np.float32)
    for a in range(0,n,8192):
        b=min(a+8192,n);context=np.column_stack((x[a:b,:256],x[a:b,448:456],experts[a:b,2:4]))
        hidden=np.maximum(context@w['adapt.0.weight'].T+w['adapt.0.bias'],0)
        raw=experts[a:b,:4]@w['combine_weight'].T+w['combine_bias']+hidden@w['adapt.3.weight'].T+w['adapt.3.bias']
        prior[a:b]=calibrate(raw.astype(np.float32),PARENT['joint_calibration'])
    init=calibrate((prior+ALPHA*basis[:,16:18].astype(np.float32)).astype(np.float32),CALIB)
    initial_error=float(abs(init-base).max());assert initial_error<2e-6,initial_error
    # Release heavyweight checkpoint objects before full-batch optimization.
    del checkpoint,joint,w,x
    zz=torch.from_numpy(np.column_stack((z,np.ones(n))));yy=torch.from_numpy(y);pp=torch.from_numpy(prior.astype(np.float64));delta=torch.from_numpy(basis[:,16:18].copy());bb=torch.from_numpy(np.clip(base,-2,2))
    alpha=torch.from_numpy(ALPHA.astype(np.float64));scales=torch.tensor(CALIB['scales'],dtype=torch.float64);powers=torch.tensor(CALIB['powers'],dtype=torch.float64)
    names=[];coefs=[];reports=[];start=time.perf_counter()
    for source_name in ('balanced','unmasked'):
        source_weight=np.ones(n);source_weight[163840:]=.25+.75*(source[163840:]>.5) if source_name=='balanced' else .35
        ww=torch.from_numpy(source_weight[:,None]*abs(y));total=ww.sum(0);my=(ww*yy).sum(0)/total;centered=yy-my;vy=(ww*centered.square()).sum(0)/total
        mp0=(ww*bb).sum(0)/total;vp0=(ww*(bb-mp0).square()).sum(0)/total
        for penalty in (.001,.01,.1):
            coef=torch.zeros((2,19),dtype=torch.float64,requires_grad=True);opt=torch.optim.LBFGS([coef],lr=1,max_iter=30,max_eval=50,tolerance_grad=1e-8,tolerance_change=1e-11,history_size=10,line_search_fn='strong_wolfe')
            calls=0
            def closure():
                nonlocal calls
                opt.zero_grad();raw=pp+alpha*(delta+zz@coef.T)
                pred=(scales*raw.sign()*raw.abs().clamp_min(1e-8).pow(powers)).clamp(-2,2)
                mp=(ww*pred).sum(0)/total;center=pred-mp;vp=(ww*center.square()).sum(0)/total
                rho=(ww*centered*center).sum(0)/total/torch.sqrt(vy*vp)
                anchor=((ww*(pred-bb).square()).sum(0)/total/vp0).mean()
                ridge=coef[:,:18].square().sum()+.1*coef[:,18].square().sum()
                loss=-rho.mean()+penalty*ridge+.01*anchor;assert torch.isfinite(loss);loss.backward();assert torch.isfinite(coef.grad).all();calls+=1;return loss
            loss=float(opt.step(closure));name=f'{source_name}_ridge{penalty:g}';values=coef.detach().numpy().copy();names.append(name);coefs.append(values)
            report=dict(name=name,closure_calls=calls,initial_objective=loss,parameter_norm=float(np.linalg.norm(values)),elapsed_seconds=round(time.perf_counter()-start,1));reports.append(report);event('full_global_metric_fit',**report)
    np.savez(RUN/'fits.npz',names=np.asarray(names),mean=mean,std=std,**{f'coef_{i}':c for i,c in enumerate(coefs)})
    np.savez(RUN/'training_basis.npz',basis=basis.astype(np.float32),prior=prior)
    report=dict(rows=n,fit_parameters_per_model=38,candidates=reports,parent='frozen15',initial_parent_reproduction_error=initial_error,
                objective='Exact full-fit mean weighted Pearson with clipped labels/predictions, ridge and1%relative prediction-variance anchor; float64L-BFGS',
                normalization='Only163840originalfit rows',fit_groups='640originalfit+469valid%4==0',mask_is_input=False,
                inference='Fold the38coefficients into existing14out/skip matrices. Architecture and callback work unchanged from15.')
    (RUN/'training_complete.json').write_text(json.dumps(report,indent=2));event('full_global_metric_training_complete',rows=n,candidates=len(names))


if __name__=='__main__':main()
