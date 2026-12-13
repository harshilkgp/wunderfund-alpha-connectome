"""OOF forecast stacking on468 groups, then a frozen936-sequence audit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission10.helpers.common import *
from submission10.helpers.bundle import runtime_screen
from submission10.helpers.stacking import design
from submission10.helpers.fast_calibration import calibration_moments
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits


def cache(states,model_config):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True);digest=hashlib.sha256()
    digest.update(json.dumps(model_config,sort_keys=True).encode());digest.update(b'causal-a-conditioned-stack-v1')
    for name,state in states.items():
        digest.update(name.encode())
        for key,value in state.items():digest.update(key.encode());digest.update(value.numpy().tobytes())
    fingerprint=digest.hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,candidates=list(states),config=model_config),indent=2))
    groups=np.arange(2,1873,4);missing=[int(g) for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    nets={}
    for name,state in states.items():
        model=SpectralNet(**model_config);model.load_state_dict(state);model.eval();nets[name]=model
    latent={};shared_checks={}
    for name,state in states.items():
        if name.startswith('refit_'):
            for key in state:
                if not key.startswith(('head.','skip.')):assert torch.equal(state[key],states['epoch2_ema'][key]),(name,key)
    def capture(module,args,out):latent['parent']=out.detach()
    hook=nets['epoch2_ema'].norm.register_forward_hook(capture)
    norm=normalizer();reader_box={}
    def prepare(g):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('valid')
        x,y,mask=reader_box['reader'].read(g);assert not mask[:99].any()
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        rows=np.flatnonzero(mask|alt);return features(x,norm),y[rows],mask[rows],alt[rows],rows,x[rows,104:112].copy()
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,missing[0])
        for pos,g in enumerate(missing):
            f,y,mask,alt,rows,a=future.result()
            if pos+1<len(missing):future=pool.submit(prepare,missing[pos+1])
            result=dict(y=y,scored=mask,alternate=alt,rows=rows.astype(np.int16),a=a)
            with torch.no_grad():
                xx=torch.from_numpy(f[None])
                for name,net in nets.items():
                    if name.startswith('refit_'):
                        pp=(net.head(latent['parent'][:,rows//model_config['stride']])+net.skip(xx[:,rows])).numpy()[0].copy()
                        if name not in shared_checks:
                            full=net(xx,return_states=False)[0].numpy()[0,rows]
                            error=float(abs(pp-full).max());assert error<2e-5,error;shared_checks[name]=error
                        result[name]=pp
                    else:result[name]=net(xx,return_states=False)[0].numpy()[0,rows].copy()
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,path)
            if (pos+1)%16==0 or pos+1==len(missing):
                elapsed=time.perf_counter()-start;event('spectral_selection_cache',sequences=len(groups)-len(missing)+pos+1,total=len(groups),
                  seconds=round(elapsed,1),remaining_minutes=round(elapsed/(pos+1)*(len(missing)-pos-1)/60,1))
    hook.remove()
    (RUN/'shared_encoder_checks.json').write_text(json.dumps(dict(shared_parent='epoch2_ema',first_sequence_errors=shared_checks,encoder_parameters_identical=True),indent=2))
    return folder


def fit(gram,rhs,ridge=.02):
    coefficients=[];biases=[]
    for k in range(2):
        q=gram[k];r=rhs[k];total=q[0,0];mx=q[0,1:]/total;my=r[0]/total
        cov=q[1:,1:]/total-np.outer(mx,mx);std=np.sqrt(np.maximum(np.diag(cov),1e-8))
        beta=np.linalg.solve(cov/std[:,None]/std[None,:]+ridge*np.eye(len(std)),(r[1:]/total-mx*my)/std)
        coef=beta/std;coefficients.append(coef);biases.append(my-coef@mx)
    return np.asarray(coefficients,np.float32),np.asarray(biases,np.float32)


def select(states,model_config,control):
    timing=runtime_screen(states,model_config,control);folder=cache(states,model_config)
    families=[k for k,v in timing['results'].items() if v['local_runtime_screen_passed']]
    names=list(states);groups=np.arange(2,1873,4);stack_families=[f for f in families if f!='spectral']
    norm=normalizer();a_mean=norm['mean'][104:112];a_std=norm['std'][104:112]
    statistics={}
    for name in names:
        for family in stack_families:
            count=6 if family.startswith('joint_') else 4
            size=count+8+8*count+1 if family.endswith('_gated') else count+1
            statistics[name,family]=(np.zeros((3,2,size,size)),np.zeros((3,2,size)))
    def inputs(d,bases,name,family):
        if family.startswith('joint_'):
            return design(bases['gru_spectral'],d[name],d['a'],a_mean,a_std,family.endswith('_gated'),cnn=bases['tcn_spectral'])
        base_family=family.removesuffix('_gated')
        return design(bases[base_family],d[name],d['a'],a_mean,a_std,family.endswith('_gated'))
    def data(g):
        with np.load(folder/f'{g:05d}.npz') as z:d={k:z[k] for k in z.files}
        return d,selection_bases(g,d['rows'],d['y'],control)
    for group_index,g in enumerate(groups):
        d,bases=data(int(g));keep=d['scored'];yy=d['y'][keep].astype(np.float64);fold=1+(g%8==6)
        for i,name in enumerate(names):
            for j,family in enumerate(stack_families):
                x=np.column_stack((np.ones(len(yy)),inputs(d,bases,name,family)[keep])).astype(np.float64)
                gram,rhs=statistics[name,family]
                for k in range(2):
                    weights=abs(yy[:,k]);q=x.T@(weights[:,None]*x);r=x.T@(weights*yy[:,k])
                    for subset in (0,fold):gram[subset,k]+=q;rhs[subset,k]+=r
        if (group_index+1)%32==0:event('spectral_stack_statistics',sequences=group_index+1,total=len(groups))
    fits={}
    for i,name in enumerate(names):
        for j,family in enumerate(stack_families):
            gram,rhs=statistics[name,family];ridge=.1 if family.endswith('_gated') else .02
            fits[name,family]=[fit(gram[k],rhs[k],ridge) for k in range(3)]
    grid=[dict(scale=s,power=p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
    totals=np.zeros((len(names),len(families),2,len(grid),2,6));alts=np.zeros_like(totals)
    reference=np.zeros((2,6));reference_alt=np.zeros_like(reference)
    for group_index,g in enumerate(groups):
        d,bases=data(int(g));yy=d['y'];keep=d['scored'];alternate=d['alternate'];opposite=2-(g%8==6)
        reference+=moments(yy[keep],bases['control_spectral'][keep]);reference_alt+=moments(yy[alternate],bases['control_spectral'][alternate])
        for i,name in enumerate(names):
            for j,family in enumerate(families):
                if family=='spectral':preds=(d[name],d[name])
                else:
                    x=inputs(d,bases,name,family);models=fits[name,family]
                    preds=tuple(x@models[k][0].T+models[k][1] for k in (opposite,0))
                for source,p in enumerate(preds):
                    reduced=calibration_moments(yy,p,keep,alternate)
                    totals[i,j,source]+=reduced[0];alts[i,j,source]+=reduced[1]
        if (group_index+1)%16==0:event('spectral_stack_calibration',sequences=group_index+1,total=len(groups))
    scores=score(totals);alternates=score(alts);floor=score(reference_alt);choices=[]
    for i,name in enumerate(names):
        for j,family in enumerate(families):
            # The competition averages the TWO target correlations. Allow
            # target tradeoffs only when the mean alternate metric improves,
            # for both held-out stack predictions and the deployed refit.
            oo=alternates[i,j,0];rr=alternates[i,j,1];ss=scores[i,j,0]
            eligible=((oo[:,0,None]+oo[None,:,1])/2>=floor.mean()-1e-12)&((rr[:,0,None]+rr[None,:,1])/2>=floor.mean()-1e-12)
            if not eligible.any():continue
            mean_score=(ss[:,0,None]+ss[None,:,1])/2
            index=np.unravel_index(np.argmax(np.where(eligible,mean_score,-np.inf)),eligible.shape)
            candidate=dict(name=name,family=family,scales=[grid[k]['scale'] for k in index],powers=[grid[k]['power'] for k in index],
              selection_target_scores=[float(scores[i,j,0,index[k],k]) for k in range(2)],
              refit_selection_target_scores=[float(scores[i,j,1,index[k],k]) for k in range(2)],
              alternate_selection_target_scores=[float(alternates[i,j,0,index[k],k]) for k in range(2)],
              alternate_refit_target_scores=[float(alternates[i,j,1,index[k],k]) for k in range(2)])
            candidate['fused']=bool(timing['results'][family].get('fused',False))
            candidate['selection_score']=float(np.mean(candidate['selection_target_scores']))
            if family!='spectral':
                coefficient,bias=fits[name,family][0];candidate.update(coef=coefficient.tolist(),bias=bias.tolist(),ridge=.1 if family.endswith('_gated') else .02,
                  stack_input_order=[family+'_t0',family+'_t1','spectral_t0','spectral_t1'])
                if family.startswith('joint_'):candidate['stack_input_order']=['gru_t0','gru_t1','cnn_t0','cnn_t1','spectral_t0','spectral_t1']
                if family.endswith('_gated'):
                    count=6 if family.startswith('joint_') else 4
                    candidate.update(a_mean=a_mean.tolist(),a_std=a_std.tolist(),a_clip=3.,
                      conditional_stack=f'{count+8+8*count}features:{count}forecasts,eightoriginal-fit-standardizedcurrenta,{8*count}a*forecast interactions; ridge0.1; sequenceOOF',
                      stack_input_order=candidate['stack_input_order']+[f'a{j}' for j in range(8)]+[f'a{j}*forecast{k}' for j in range(8) for k in range(count)])
            choices.append(candidate)
    reference_score=float(score(reference).mean());best=max(choices,key=lambda c:c['selection_score']) if choices else None
    selected=best if best and best['selection_score']>reference_score else dict(name='unchanged_control',family='control',selection_score=reference_score)
    config=dict(**selected,candidates=choices,control=control,model_config=model_config,
      control_selection_score=reference_score,control_selection_target_scores=score(reference).tolist(),
      alternate_reference_target_scores=floor.tolist(),alternate_floor_mean=float(floor.mean()),eligible_runtime_families=families,selection_groups=groups.tolist(),
      selection_rule='All468valid groups%4==2; forecast stack uses two-fold held-out predictions (%8==2 versus6), then refits allselection. TWO-TARGET MEAN every20 must match control for OOF AND refit, consistent with the competition mean objective; settings frozen before audit.',
      audit_rule='Write settings first, then all936odd groups; no audit-based coefficient/checkpoint selection',
      public_score=None,requested_public_score=.67,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('spectral_selection_frozen',name=config['name'],family=config['family'],
      selection_score=config['selection_score'],reference_score=reference_score)
    return config


def apply(spectral,bases,config,raw_a=None):
    if config['family']=='spectral':raw=spectral
    else:
        gated=config['family'].endswith('_gated');joint=config['family'].startswith('joint_')
        base=bases['gru_spectral'] if joint else bases[config['family'].removesuffix('_gated')]
        x=design(base,spectral,raw_a,np.asarray(config.get('a_mean',np.zeros(8)),np.float32),
                 np.asarray(config.get('a_std',np.ones(8)),np.float32),gated,cnn=bases['tcn_spectral'] if joint else None)
        raw=x@np.asarray(config['coef'],np.float32).T+np.asarray(config['bias'],np.float32)
    return calibrate(raw,config)


def audit(states,config):
    if config['name']=='unchanged_control':event('no_spectral_improvement');return None
    model=SpectralNet(**config['model_config']);model.load_state_dict(states[config['name']]);model.eval()
    forecasters=Forecasters(config['control']);norm=normalizer();groups=np.arange(1,1873,2)
    reader_box={}
    def prepare(g):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('valid')
        x,y,mask=reader_box['reader'].read(int(g));assert not mask[:99].any()
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(mask|alt)
        return x,features(x,norm),y[rows],mask[rows],alt[rows],rows
    records=[];start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,int(groups[0]))
        for pos,g in enumerate(groups):
            x,f,y,mask,alt,rows=future.result()
            if pos+1<len(groups):future=pool.submit(prepare,int(groups[pos+1]))
            with torch.no_grad():spectral=model(torch.from_numpy(f[None]),return_states=False)[0].numpy()[0,rows].copy()
            bases,public=forecasters.predict(x,rows);preds=(apply(spectral,bases,config,x[rows,104:112]),bases['control_spectral'],public)
            records.append([np.stack([moments(y[keep],p[keep]) for p in preds]) for keep in (mask,alt)])
            if (pos+1)%16==0 or pos+1==len(groups):event('spectral_frozen_audit',sequences=pos+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);scores=score(values.sum(0));rng=np.random.default_rng(100311);draws=[]
    for _ in range(2000):
        sampled=score(values[rng.integers(0,len(values),len(values))].sum(0))
        draws.append(np.stack((sampled[:,0].mean(1)-sampled[:,1].mean(1),sampled[:,0].mean(1)-sampled[:,2].mean(1))))
    intervals=np.quantile(draws,[.025,.975],axis=0)
    expected=json.loads((ROOT/'runs/v9_recurrent/audit_report.json').read_text())
    for domain,index in (('official',0),('every20',1)):
        np.testing.assert_allclose(scores[index,2],[expected[domain]['t0'],expected[domain]['t1']],atol=2e-7,rtol=0)
    if config['control']['source']=='submission11':
        expected=json.loads((ROOT/'runs/v11_joint/audit_report.json').read_text())
        np.testing.assert_allclose(scores[0,1],[expected['official']['t0'],expected['official']['t1']],atol=2e-7,rtol=0)
    elif config['control']['source']=='submission12':
        expected=json.loads((ROOT/'runs/v12_latent/audit_report.json').read_text())
        np.testing.assert_allclose(scores[0,1],[expected['official']['t0'],expected['official']['t1']],atol=2e-7,rtol=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    gain=scores[:,0].mean(1)-scores[:,1].mean(1);public_gain=scores[:,0].mean(1)-scores[:,2].mean(1)
    report=dict(candidate=config['name'],family=config['family'],audit_sequences=len(groups),official=result(scores[0,0]),every20=result(scores[1,0]),
      previous_control=result(scores[0,1]),previous_control_every20=result(scores[1,1]),public_model9=result(scores[0,2]),public_model9_every20=result(scores[1,2]),
      official_gain_vs_control=float(gain[0]),every20_gain_vs_control=float(gain[1]),
      official_gain_vs_public9=float(public_gain[0]),every20_gain_vs_public9=float(public_gain[1]),
      paired_sequence_bootstrap_gain_interval95=intervals[:,0,0].tolist(),every20_paired_sequence_bootstrap_gain_interval95=intervals[:,0,1].tolist(),
      gain_vs_public9_interval95=intervals[:,1,0].tolist(),known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False,
      limitation='Supplied validation has been repeatedly examined. Local gains and bootstrap intervals do not verify hidden/public score0.67.')
    report['quality_gate_passed']=bool(gain[0]>0 and gain[1]>=0 and public_gain[0]>0 and public_gain[1]>=0 and intervals[0,0,0]>0)
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('spectral_audit_complete',**report)
    return report


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    if not (RUN/'refit_complete.json').exists():
        import subprocess
        event('anchored_readout_fit_starting')
        subprocess.run([sys.executable,str(ROOT/'submission10/helpers/refit.py')],cwd=str(ROOT),check=True,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    states,model_config=candidates();control=freeze_control();path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select(states,model_config,control)
    if not (RUN/'audit_report.json').exists():audit(states,config)


if __name__=='__main__':main()
