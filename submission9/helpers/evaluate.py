"""Full free-running selection and a frozen sequence audit for GRU fine-tuning."""
from core import *
import hashlib,json,time,gc,threading
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission2.helpers.improve_model import read_group
from submission8.helpers.evaluate import moments,score,calibrate
from submission8.helpers.joint import legacy_data,legacy_calibrate,apply as tcn_apply


def status(phase,**extra):
    value=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    path=RUN/'evaluation_status.json';tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,path)
    print(json.dumps(value),flush=True)


def states():
    result={}
    base=RecurrentModel().upper.state_dict()
    for epoch in (1,2):
        checkpoint=torch.load(RUN/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)
        for source in ('model','ema'):
            result[f'pass{epoch}_{source}']=checkpoint[source]
        result[f'pass{epoch}_half']={k:.5*base[k]+.5*checkpoint['model'][k] for k in base}
    return result


def full_prediction(lower,fixed,session,model):
    h=session.run(['hidden'],{'lower':lower[:,None],
                 'initial':np.zeros((1,1,128),np.float32)})[0][:,0,0]
    with torch.no_grad():
        return model.readout(torch.from_numpy(h[None]),torch.from_numpy(fixed[None])).numpy()[0]


def prepare_validation(group):
    """Each preparation thread owns its file reader and frozen lower GRU."""
    if not hasattr(prepare_validation,'local'):prepare_validation.local=threading.local()
    local=prepare_validation.local
    if not hasattr(local,'reader'):
        local.reader=pq.ParquetFile(ROOT/'datasets/valid.parquet',memory_map=True)
        local.encoder=lower_encoder()
    table,seq,need,x,y=read_group(local.reader,int(group))
    lower=encode_lower(local.encoder,x);fixed=fixed_features(x)
    mask=need & table['is_scored'].to_numpy().astype(bool)
    alternate=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
    return x,np.clip(y,-2,2),lower,fixed,mask,alternate


def check_lower_encoder():
    reader=pq.ParquetFile(ROOT/'datasets/valid.parquet',memory_map=True)
    _,_,_,x,_=read_group(reader,0)
    full=baseline_encoder();lower,_=encode(full,x)
    fast=encode_lower(lower_encoder(),x)
    error=float(np.max(abs(fast-lower)))
    np.testing.assert_allclose(fast,lower,atol=1e-6,rtol=1e-6)
    status('frozen_lower_encoder_verified',max_error=error)


def selection_predictions(checkpoints,groups):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256()
    digest.update(SOURCE.read_bytes())
    for name,state in checkpoints.items():
        digest.update(name.encode())
        for key,value in state.items():digest.update(key.encode());digest.update(value.numpy().tobytes())
    fingerprint=digest.hexdigest();manifest=folder/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint']!=fingerprint:
        raise ValueError('Prediction cache has different upper GRU weights')
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,candidates=list(checkpoints)),indent=2))
    missing=[int(g) for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    nets={};sessions={}
    for name,state in checkpoints.items():
        model=RecurrentModel();model.upper.load_state_dict(state);model.eval()
        nets[name]=model;sessions[name]=upper_session(model.export_weights())
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool, ThreadPoolExecutor(max_workers=1) as prep:
        next_data=prep.submit(prepare_validation,missing[0])
        for pos,group in enumerate(missing):
            x,y,lower,fixed,mask,alternate=next_data.result()
            if pos+1<len(missing):next_data=prep.submit(prepare_validation,missing[pos+1])
            rows=np.flatnonzero(mask|alternate)
            pending={name:pool.submit(full_prediction,lower,fixed,sessions[name],nets[name]) for name in checkpoints}
            result=dict(y=np.clip(y[rows],-2,2),scored=mask[rows],alternate=alternate[rows],rows=rows.astype(np.int16))
            for name,future in pending.items():result[name]=future.result()[rows].copy()
            path=folder/f'{group:05d}.npz';tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,**result);os.replace(tmp,path)
            if (pos+1)%16==0 or pos+1==len(missing):
                elapsed=time.perf_counter()-start
                status('full_rollout_selection',sequences=len(groups)-len(missing)+pos+1,total=len(groups),
                       seconds=round(elapsed,1),remaining_minutes=round(elapsed/(pos+1)*(len(missing)-pos-1)/60,1))
    return folder


def fit_forecast_stack(gram,rhs,ridge=.02):
    coef=[];bias=[]
    for k in range(2):
        q=gram[k];r=rhs[k];w=q[0,0];mx=q[0,1:]/w;my=r[0]/w
        cov=q[1:,1:]/w-np.outer(mx,mx);std=np.sqrt(np.maximum(np.diag(cov),1e-8))
        signal=(r[1:]/w-mx*my)/std
        beta=np.linalg.solve(cov/std[:,None]/std[None,:]+ridge*np.eye(4),signal)
        co=beta/std;coef.append(co);bias.append(my-co@mx)
    return np.asarray(coef,np.float32),np.asarray(bias,np.float32)


def select(checkpoints,groups):
    folder=selection_predictions(checkpoints,groups)
    base=legacy_data();names=['original_control']+list(checkpoints)
    gram=np.zeros((len(names),3,2,5,5));rhs=np.zeros((len(names),3,2,5))
    def data(group):
        a,b=base['starts'][group:group+2]
        with np.load(folder/f'{group:05d}.npz') as d:result={k:d[k] for k in d.files}
        with np.load(ROOT/f'runs/v8_tcn/selection_cache/{group:05d}.npz') as d:
            np.testing.assert_array_equal(result['y'],d['y'])
            np.testing.assert_array_equal(result['rows'],d['rows'])
            tcn=d['adapt_epoch1_model']
        np.testing.assert_array_equal(result['y'],base['y'][a:b])
        result['original_control']=base['raw'][a:b]
        return result,tcn,base['raw'][a:b]
    for group in groups:
        d,tcn,old=data(int(group));keep=d['scored'];y=d['y'][keep].astype(np.float64)
        fold=1+(0 if group%8==2 else 1)
        for i,name in enumerate(names):
            x=np.column_stack((np.ones(len(y)),d[name][keep],tcn[keep])).astype(np.float64)
            for k in range(2):
                w=abs(y[:,k]);q=x.T@(w[:,None]*x);r=x.T@(w*y[:,k])
                for subset in (0,fold):gram[i,subset,k]+=q;rhs[i,subset,k]+=r
    coefficients=[];biases=[]
    for i in range(len(names)):
        fits=[fit_forecast_stack(gram[i,j],rhs[i,j]) for j in range(3)]
        coefficients.append(np.stack([v[0] for v in fits]));biases.append(np.stack([v[1] for v in fits]))
    grid=[dict(scale=s,power=p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
    # Separate sums for pure recurrence, OOF stack, deployed all-selection refit.
    totals=np.zeros((len(names),3,len(grid),2,6));alts=np.zeros_like(totals)
    old_official=np.zeros((2,6));old_alt=np.zeros((2,6))
    for group in groups:
        d,tcn,old=data(int(group));y=d['y'];keep=d['scored'];alternate=d['alternate']
        old_official+=moments(y[keep],legacy_calibrate(old)[keep])
        old_alt+=moments(y[alternate],legacy_calibrate(old)[alternate])
        fold=0 if group%8==2 else 1
        for i,name in enumerate(names):
            x=np.column_stack((d[name],tcn))
            preds=(d[name],x@coefficients[i][2-fold].T+biases[i][2-fold],
                           x@coefficients[i][0].T+biases[i][0])
            for family,p in enumerate(preds):
                for j,cfg in enumerate(grid):
                    pp=cfg['scale']*np.sign(p)*abs(p)**cfg['power']
                    totals[i,family,j]+=moments(y[keep],pp[keep])
                    alts[i,family,j]+=moments(y[alternate],pp[alternate])
    scores=score(totals);alternate_scores=score(alts);floor=score(old_alt);candidates=[]
    for i,name in enumerate(names):
        for family in (0,1):
            eligible=alternate_scores[i,family]>=floor[None,:]-1e-12
            if family==1:eligible &= alternate_scores[i,2]>=floor[None,:]-1e-12
            if not np.all(eligible.any(0)):continue
            choice=np.argmax(np.where(eligible,scores[i,family],-np.inf),axis=0)
            candidate=dict(name=name,family='gru' if family==0 else 'gru_tcn_stack',
                scales=[grid[j]['scale'] for j in choice],powers=[grid[j]['power'] for j in choice],
                selection_target_scores=[float(scores[i,family,choice[k],k]) for k in range(2)],
                alternate_selection_target_scores=[float(alternate_scores[i,family,choice[k],k]) for k in range(2)])
            candidate['selection_score']=float(np.mean(candidate['selection_target_scores']))
            if family==1:
                candidate.update(stack_coef=coefficients[i][0].tolist(),stack_bias=biases[i][0].tolist(),
                   stack_input_order=['gru_t0','gru_t1','tcn_t0','tcn_t1'],stack_ridge=.02,
                   refit_selection_target_scores=[float(scores[i,2,choice[k],k]) for k in range(2)])
            candidates.append(candidate)
    # Include the EXACT fixed model4, without a new calibration search.
    old_score=score(old_official)
    candidates.append(dict(name='original_control',family='gru',scales=[1.5,1.],powers=[1.,.85],
                       selection_target_scores=old_score.tolist(),selection_score=float(old_score.mean()),
                       alternate_selection_target_scores=floor.tolist()))
    chosen=max(candidates,key=lambda x:x['selection_score'])
    config=dict(**chosen,candidates=candidates,selection_groups=groups.tolist(),
        selection_rule='468 complete valid groups%4==2; global WP. Stack selection uses two-fold predictions (%8==2 versus 6), then refits coefficients on all selection groups.',
        alternate_constraint='Both targets every20 WP must match or exceed the fixed submission4; OOF and deployed refit constrained.',
        audit_rule='936 odd valid groups, only after this file is written',
        mask_is_input=False,public_leaderboard_score=None,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2))
    status('selection_frozen',candidate=config['name'],family=config['family'],
           selection_score=config['selection_score'],old4_score=float(old_score.mean()))
    return config


def apply(gru,tcn,config):
    if config['family']=='gru':p=gru
    else:p=np.column_stack((gru,tcn))@np.asarray(config['stack_coef'],np.float32).T+np.asarray(config['stack_bias'],np.float32)
    return calibrate(p,config)


def audit(checkpoints,config):
    # Do not run a new audit for the unchanged model8 control.
    if config['name']=='original_control':
        status('no_recurrent_improvement',selection_score=config['selection_score'])
        return None
    model=RecurrentModel();model.upper.load_state_dict(checkpoints[config['name']]);model.eval()
    upper=upper_session(model.export_weights())
    base=legacy_data()
    from submission8.helpers.model import TemporalNet
    from submission8.helpers.data import features
    tcn=TemporalNet();tcn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',weights_only=False,map_location='cpu')['model']);tcn.eval()
    with np.load(ROOT/'runs/v8_tcn/normalizer.npz') as z:norm={k:z[k] for k in z.files}
    config8=json.loads((ROOT/'runs/v8_tcn/frozen_selection.json').read_text())
    groups=np.arange(1,1873,2);records=[];started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as prep:
        pending={int(g):prep.submit(prepare_validation,int(g)) for g in groups[:2]}
        for pos,group in enumerate(groups):
            x,y,lower,fixed,mask,alt=pending.pop(int(group)).result()
            if pos+2<len(groups):
                g=int(groups[pos+2]);pending[g]=prep.submit(prepare_validation,g)
            raw=full_prediction(lower,fixed,upper,model)
            with torch.no_grad():cnn=tcn(torch.from_numpy(features(x,norm)[None]))[0].numpy()[0]
            rows=np.flatnonzero(mask|alt)
            a,b=base['starts'][group:group+2]
            np.testing.assert_array_equal(y[rows],base['y'][a:b])
            old=base['raw'][a:b];pred=apply(raw[rows],cnn[rows],config)
            prev8=tcn_apply(cnn[rows],old,config8);prev4=legacy_calibrate(old)
            rec=[]
            for keep in (mask[rows],alt[rows]):
                rec.append(np.stack([moments(y[rows][keep],v[keep]) for v in (pred,prev8,prev4)]))
            records.append(rec)
            if (pos+1)%16==0 or pos+1==len(groups):
                status('frozen_sequence_audit',sequences=pos+1,total=len(groups),seconds=round(time.perf_counter()-started,1))
    values=np.asarray(records);scores=score(values.sum(0));rng=np.random.default_rng(82113);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0))
        draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    intervals=np.quantile(np.asarray(draws),[.025,.975],axis=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    previous7=json.loads((ROOT/'runs/v8_tcn/audit_report.json').read_text())
    report=dict(candidate=config['name'],family=config['family'],audit_sequences=len(groups),
       official=result(scores[0,0]),every20=result(scores[1,0]),
       previous8=result(scores[0,1]),previous8_every20=result(scores[1,1]),
       previous4=result(scores[0,2]),previous4_every20=result(scores[1,2]),
       previous7=previous7['old_submission7'],previous7_every20=previous7['old_submission7_every20'],
       gain_vs_previous8=float(scores[0,0].mean()-scores[0,1].mean()),
       every20_gain_vs_previous8=float(scores[1,0].mean()-scores[1,1].mean()),
       paired_sequence_bootstrap_gain_vs_previous8_interval95=intervals[:,0].tolist(),
       every20_paired_sequence_bootstrap_gain_vs_previous8_interval95=intervals[:,1].tolist(),
       public_leaderboard_score=None,requested_score_verified=False,
       limitation='Supplied validation has been examined before. A local gain is not verification of a hidden/public score above 0.665.')
    report['quality_gate_passed']=bool(report['gain_vs_previous8']>0 and report['every20_gain_vs_previous8']>0 and intervals[0,0]>0)
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2))
    status('audit_complete',**report)
    return report


def main():
    torch.set_num_interop_threads(1);torch.set_num_threads(1);torch.set_flush_denormal(True)
    threadpool_limits(limits=1)
    check_lower_encoder()
    checkpoints=states();groups=np.arange(2,1873,4)
    path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select(checkpoints,groups)
    if not (RUN/'audit_report.json').exists():audit(checkpoints,config)


if __name__=='__main__':main()
