"""Compare standalone and complementary new-backbone models without audit tuning."""
from pathlib import Path
import sys,json,time,gc
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from submission8.helpers.data import RUN,Reader,features,splits
from submission8.helpers.model import TemporalNet
from submission8.helpers.evaluate import moments,score,calibrate,cache
from utils import GlobalAccumulator


def legacy_data():
    with np.load(ROOT/'runs/adapt_v6/final_validation.npz',allow_pickle=False) as d:
        result={key:d[key] for key in ('y','raw','group','scored','alternate')}
    if not np.all(result['group'][1:]>=result['group'][:-1]):raise ValueError('Legacy cache not sorted')
    result['starts']=np.searchsorted(result['group'],np.arange(1874));return result


def legacy_calibrate(p):
    return np.column_stack([p[:,0]*1.5,np.sign(p[:,1])*abs(p[:,1])**.85]).astype(np.float32)


def apply(new,old,config):
    if config.get('family','standalone')=='standalone':return calibrate(new,config)
    if config['family']=='stacked':
        x=np.column_stack((old,new));p=x@np.asarray(config['stack_coef'],np.float32).T+np.asarray(config['stack_bias'],np.float32)
        return calibrate(p,config)
    means=np.asarray(config['means'],np.float32);stds=np.asarray(config['stds'],np.float32)
    blend=np.asarray(config['blend'],np.float32)
    z=(np.float32(1)-blend)*((old-means[0])/stds[0])+blend*((new-means[1])/stds[1])
    return calibrate(z,config)


def raw_stats(m):
    w=m[:,0];mean=m[:,3]/w;std=np.sqrt(np.maximum(m[:,4]/w-mean*mean,1e-8))
    return mean.astype(np.float32),std.astype(np.float32)


def select_stacked(folder,base,states,groups,alt_floor):
    """Fit only four forecast coefficients per target, not another backbone.

    Target-specific absolute-label weights define centered standardized ridge
    systems. Odd audit groups never enter these sums or calibration choices.
    """
    # Set 0 fits all selection groups for deployment; sets 1/2 are alternating
    # selection folds. Model/calibration selection uses the opposite fold's
    # coefficients so it cannot benefit from resubstitution of these labels.
    gram=np.zeros((len(states),3,2,5,5));rhs=np.zeros((len(states),3,2,5));ridge=.02
    for g in groups:
        a,b=base['starts'][g:g+2];fold=0 if g%8==2 else 1
        with np.load(folder/f'{g:05d}.npz',allow_pickle=False) as d:
            keep=d['scored'];y=d['y'][keep].astype(np.float64);old=base['raw'][a:b][keep]
            for i,name in enumerate(states):
                x=np.column_stack((np.ones(len(y)),old,d[name][keep])).astype(np.float64)
                for k in range(2):
                    w=abs(y[:,k]);q=x.T@(w[:,None]*x);r=x.T@(w*y[:,k])
                    for subset in (0,1+fold):gram[i,subset,k]+=q;rhs[i,subset,k]+=r
    coefficients=[];biases=[]
    for i in range(len(states)):
        subsets_co=[];subsets_bi=[]
        for subset in range(3):
            co=[];bi=[]
            for k in range(2):
                q=gram[i,subset,k];r=rhs[i,subset,k];weight=q[0,0];mx=q[0,1:]/weight;my=r[0]/weight
                cov=q[1:,1:]/weight-np.outer(mx,mx);scale=np.sqrt(np.maximum(np.diag(cov),1e-8))
                signal=(r[1:]/weight-mx*my)/scale
                beta=np.linalg.solve(cov/scale[:,None]/scale[None,:]+ridge*np.eye(4),signal)
                coef=beta/scale;co.append(coef);bi.append(my-coef@mx)
            subsets_co.append(co);subsets_bi.append(bi)
        coefficients.append(np.asarray(subsets_co,np.float32));biases.append(np.asarray(subsets_bi,np.float32))
    grid=[dict(scale=s,power=p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
    totals=np.zeros((len(states),len(grid),2,6));alt_totals=np.zeros_like(totals);refit_totals=np.zeros_like(totals);refit_alt=np.zeros_like(totals)
    for g in groups:
        a,b=base['starts'][g:g+2];fold=0 if g%8==2 else 1
        with np.load(folder/f'{g:05d}.npz',allow_pickle=False) as d:
            keep=d['scored'];alt=d['alternate'];y=d['y'];old=base['raw'][a:b]
            for i,name in enumerate(states):
                x=np.column_stack((old,d[name]));p=x@coefficients[i][2-fold].T+biases[i][2-fold]
                refit=x@coefficients[i][0].T+biases[i][0]
                for j,cfg in enumerate(grid):
                    calibrated=cfg['scale']*np.sign(p)*abs(p)**cfg['power']
                    calibrated_refit=cfg['scale']*np.sign(refit)*abs(refit)**cfg['power']
                    totals[i,j]+=moments(y[keep],calibrated[keep]);alt_totals[i,j]+=moments(y[alt],calibrated[alt])
                    refit_totals[i,j]+=moments(y[keep],calibrated_refit[keep]);refit_alt[i,j]+=moments(y[alt],calibrated_refit[alt])
    scores=score(totals);alt_scores=score(alt_totals);refit_scores=score(refit_totals);refit_alt_scores=score(refit_alt);candidates=[]
    for i,name in enumerate(states):
        eligible=(alt_scores[i]>=alt_floor[None,:]-1e-12)&(refit_alt_scores[i]>=alt_floor[None,:]-1e-12)
        if not np.all(eligible.any(0)):continue
        choices=np.argmax(np.where(eligible,scores[i],-np.inf),axis=0)
        candidates.append(dict(name=name,family='stacked',stack_coef=coefficients[i][0].tolist(),stack_bias=biases[i][0].tolist(),
            stack_input_order=['old_t0','old_t1','new_t0','new_t1'],stack_ridge=ridge,
            stack_fit_rule='Four forecast coefficients plus intercept per target; model/calibration selection uses two-fold predictions within selection groups (%8==2 vs %8==6), then coefficients refit on all selection groups%4==2; absolute-target weights, standardized raw predictions, ridge 0.02; odd audit excluded',
            scales=[grid[j]['scale'] for j in choices],powers=[grid[j]['power'] for j in choices],
            selection_target_scores=[float(scores[i,choices[k],k]) for k in range(2)],
            alternate_selection_target_scores=[float(alt_scores[i,choices[k],k]) for k in range(2)],
            refit_selection_target_scores=[float(refit_scores[i,choices[k],k]) for k in range(2)],
            selection_score=float(np.mean([scores[i,choices[k],k] for k in range(2)]))))
    return candidates


def select(states,norm,pure,groups):
    folder,digest=cache(states,norm,groups);base=legacy_data();old_total=np.zeros((2,6));new_totals=np.zeros((len(states),2,6));reference_alt=np.zeros((2,6));pure_alt=np.zeros((2,6))
    for g in groups:
        a,b=base['starts'][g:g+2];old=base['raw'][a:b][base['scored'][a:b]]
        with np.load(folder/f'{g:05d}.npz',allow_pickle=False) as d:
            keep=d['scored'];y=d['y'][keep];np.testing.assert_array_equal(y,base['y'][a:b][base['scored'][a:b]])
            np.testing.assert_array_equal(d['y'],base['y'][a:b])
            alternate=d['alternate'];reference_alt+=moments(d['y'][alternate],legacy_calibrate(base['raw'][a:b])[alternate])
            pure_alt+=moments(d['y'][alternate],calibrate(d[pure['name']],pure)[alternate])
            old_total+=moments(y,old,clip=False)
            for i,name in enumerate(states):new_totals[i]+=moments(y,d[name][keep],clip=False)
    old_mean,old_std=raw_stats(old_total);stats=[raw_stats(m) for m in new_totals]
    grid=[dict(blend=b,scale=s,power=p,baseline=False) for b in (0.,.25,.5,.75,1.) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
    grid.append(dict(blend=0.,scale=None,power=None,baseline=True))
    totals=np.zeros((len(states),len(grid),2,6),np.float64);alt_totals=np.zeros_like(totals);started=time.perf_counter()
    for pos,g in enumerate(groups):
        a,b=base['starts'][g:g+2];old=(base['raw'][a:b]-old_mean)/old_std
        with np.load(folder/f'{g:05d}.npz',allow_pickle=False) as d:
            keep=d['scored'];alternate=d['alternate'];y=d['y']
            for i,name in enumerate(states):
                mean,std=stats[i];new=(d[name]-mean)/std
                for j,cfg in enumerate(grid):
                    if cfg['baseline']:p=legacy_calibrate(base['raw'][a:b])
                    else:
                        z=(1-cfg['blend'])*old+cfg['blend']*new
                        p=cfg['scale']*np.sign(z)*abs(z)**cfg['power']
                    totals[i,j]+=moments(y[keep],p[keep]);alt_totals[i,j]+=moments(y[alternate],p[alternate])
        if (pos+1)%64==0:
            print(json.dumps(dict(phase='ensemble_selection',sequences=pos+1,total=len(groups),seconds=round(time.perf_counter()-started,1))),flush=True)
    scores=score(totals);alt_scores=score(alt_totals);alt_floor=score(reference_alt);pure_alt_score=score(pure_alt);candidates=[]
    for i,name in enumerate(states):
        eligible=alt_scores[i]>=alt_floor[None,:]-1e-12
        choices=np.argmax(np.where(eligible,scores[i],-np.inf),axis=0);new_mean,new_std=stats[i]
        om=old_mean.copy();osd=old_std.copy();scales=[];powers=[]
        for k,j in enumerate(choices):
            if grid[j]['baseline']:om[k]=0;osd[k]=1;scales.append(1.5 if k==0 else 1.);powers.append(1. if k==0 else .85)
            else:scales.append(grid[j]['scale']);powers.append(grid[j]['power'])
        candidates.append(dict(name=name,family='ensemble',means=[om.tolist(),new_mean.tolist()],stds=[osd.tolist(),new_std.tolist()],
            blend=[grid[j]['blend'] for j in choices],scales=scales,powers=powers,
            selection_target_scores=[float(scores[i,choices[k],k]) for k in range(2)],
            alternate_selection_target_scores=[float(alt_scores[i,choices[k],k]) for k in range(2)],
            selection_score=float(np.mean([scores[i,choices[k],k] for k in range(2)]))))
    stacked=select_stacked(folder,base,states,groups,alt_floor)
    best=max(candidates+stacked,key=lambda c:c['selection_score'])
    if pure['selection_score']>=best['selection_score'] and np.all(pure_alt_score>=alt_floor-1e-12):
        config={**pure,'family':'standalone'}
    else:
        config={**best,'selection_groups':groups.tolist(),'selection_rule':pure['selection_rule'],
                'audit_rule':pure['audit_rule'],'original_train_holdout_rule':pure['original_train_holdout_rule'],'fingerprint':digest}
    config['standalone']=pure;config['ensemble_candidates']=candidates
    config['stacked_candidates']=stacked
    config['alternate_selection_floor_per_target']=alt_floor.tolist()
    config['selection_constraint']='Maximize official WP subject to each target every20 selection WP being at least the fixed submission4 reference; exact old-model control included'
    config['normalization_rule']='Fixed target-weighted prediction means/stds from selection groups only; no whole-test/whole-sequence normalization'
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2))
    print(json.dumps(dict(phase='joint_selection_frozen',family=config['family'],candidate=config['name'],
                         selection_score=config['selection_score'],blend=config.get('blend'))),flush=True)
    return config


def audit(state,norm,config,groups,holdout_count=128):
    net=TemporalNet();net.load_state_dict(state);net.eval();reader=Reader('valid');base=legacy_data();records=[];started=time.perf_counter()
    pure=config.get('standalone',config)
    for pos,g in enumerate(groups):
        x,y,mask=reader.read(g);f=features(x,norm)
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(mask|alt)
        a,b=base['starts'][g:g+2]
        np.testing.assert_array_equal(y[rows],base['y'][a:b]);np.testing.assert_array_equal(mask[rows],base['scored'][a:b])
        np.testing.assert_array_equal(alt[rows],base['alternate'][a:b])
        with torch.no_grad():new=net(torch.from_numpy(f[None]))[0].numpy()[0,rows]
        old=base['raw'][a:b];pred=apply(new,old,config);reference=legacy_calibrate(old)
        standalone=calibrate(new,pure) if pure['name']==config['name'] else None
        rec=[]
        for keep in (mask[rows],alt[rows]):rec.append(np.stack([moments(y[rows][keep],pred[keep]),moments(y[rows][keep],reference[keep])]))
        records.append(rec)
        if (pos+1)%32==0 or pos+1==len(groups):
            event=dict(phase='joint_frozen_audit',sequences=pos+1,total=len(groups),seconds=round(time.perf_counter()-started,1))
            (RUN/'evaluation_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
    del reader,base;gc.collect()
    values=np.asarray(records);totals=score(values.sum(0));gains=totals[:,0].mean(1)-totals[:,1].mean(1)
    rng=np.random.default_rng(82103);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    draws=np.asarray(draws)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    report=dict(candidate=config['name'],family=config['family'],blend=config.get('blend'),
        audit_sequences=len(groups),official=result(totals[0,0]),every20=result(totals[1,0]),
        old_submission4=result(totals[0,1]),old_submission4_every20=result(totals[1,1]),
        audit_gain_vs_submission4=float(gains[0]),every20_gain_vs_submission4=float(gains[1]),
        paired_sequence_bootstrap_gain_interval95=np.quantile(draws[:,0],[.025,.975]).tolist(),
        every20_paired_sequence_bootstrap_gain_interval95=np.quantile(draws[:,1],[.025,.975]).tolist(),
        public_leaderboard_score=None,requested_score_verified=False,
        limitation='Supplied validation has been examined in earlier development. These results do not establish a hidden leaderboard gain.')
    historical=json.loads((ROOT/'runs/v7_adapt_audit/chosen_report.json').read_text())['scores']
    def previous(key):
        d=historical[key]['models']['selected_tree']
        return dict(t0=d['targets'][0],t1=d['targets'][1],weighted_pearson=d['mean'])
    report['old_submission7']=previous('audit_official');report['old_submission7_every20']=previous('audit_alternate')
    report['audit_gain_vs_submission7']=report['official']['weighted_pearson']-report['old_submission7']['weighted_pearson']
    report['every20_gain_vs_submission7']=report['every20']['weighted_pearson']-report['old_submission7_every20']['weighted_pearson']
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values)
    # This is explicitly an independent holdout for the new component only.
    # The historical GRU/readout has seen all original-train groups, so its
    # inclusion would invalidate a claim of a new whole-ensemble holdout.
    reader=Reader('train');_,holdout=splits();holdout=holdout[:holdout_count];allrows=GlobalAccumulator();every20=GlobalAccumulator()
    for g in holdout:
        x,y,mask=reader.read(g);f=features(x,norm)
        with torch.no_grad():new=net(torch.from_numpy(f[None]))[0].numpy()[0]
        # Use fixed standalone calibration. If a different checkpoint won the
        # ensemble comparison, use its raw prediction without fitting anew.
        pred=calibrate(new,pure) if pure['name']==config['name'] else new
        alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        allrows.add(y,pred,mask);every20.add(y,pred,alt)
    report['original_train_holdout_new_component_only']=dict(groups=holdout.tolist(),all_required_rows=allrows.result(),every20=every20.result(),
        scope='Only the new network is independent of these holdout labels. The historical component was previously fitted on them.')
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);return report
