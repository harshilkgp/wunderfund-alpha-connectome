"""Choose one fusion readout on468 sequences, then audit936 frozen groups."""
from core import *
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits


def previous_control():
    control=dict(source='submission9',public_score=.65484)
    path=ROOT/'runs/v11_joint/final_outcome.json'
    if path.exists():
        outcome=json.loads(path.read_text())
        if outcome.get('quality_gate_passed') and outcome.get('local_runtime_screen_passed'):
            config=json.loads((ROOT/'runs/v11_joint/frozen_selection.json').read_text())
            control=dict(source='submission11',name=config['name'],scales=config['scales'],powers=config['powers'],public_score=None)
    return control


def cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True);digest=hashlib.sha256()
    for name,state in states.items():
        digest.update(name.encode())
        for key,v in state.items():digest.update(key.encode());digest.update(v.numpy().tobytes())
    fingerprint=digest.hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,candidates=list(states)),indent=2))
    groups=np.arange(2,1873,4);missing=[int(g) for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    engine=Extractor();nets={}
    for name,state in states.items():
        net=FusionNet();net.load_state_dict(state);net.eval();nets[name]=net
    reader_box={}
    def prepare(g):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('valid')
        x,y,m=reader_box['reader'].read(g);assert not m[:99].any();alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        rows=np.flatnonzero(m|alt);return x,y[rows],m[rows],alt[rows],rows
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,missing[0])
        for pos,g in enumerate(missing):
            x,y,m,alt,rows=future.result()
            if pos+1<len(missing):future=pool.submit(prepare,missing[pos+1])
            f,base=engine.extract(x,rows);result=dict(y=y,scored=m,alternate=alt,rows=rows.astype(np.int16),public9=base)
            with torch.no_grad():
                ff=torch.from_numpy(f);bb=torch.from_numpy(base)
                for name,net in nets.items():result[name]=net(ff,bb).numpy()
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,path)
            if (pos+1)%16==0 or pos+1==len(missing):
                elapsed=time.perf_counter()-start;event('latent_selection_predictions',groups=len(groups)-len(missing)+pos+1,total=len(groups),seconds=round(elapsed,1),
                  remaining_minutes=round(elapsed/(pos+1)*(len(missing)-pos-1)/60,1))
    return folder


def select(states):
    folder=cache(states);control=previous_control();groups=np.arange(2,1873,4);names=list(states)
    grid=[dict(scale=s,power=p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
    totals=np.zeros((len(names),len(grid),2,6));alts=np.zeros_like(totals);reference=np.zeros((2,6));reference_alt=np.zeros_like(reference)
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as z:
            y=z['y'];m=z['scored'];alt=z['alternate'];base=z['public9']
            if control['source']=='submission11':
                with np.load(ROOT/f'runs/v11_joint/selection_cache/{g:05d}.npz') as prev:
                    np.testing.assert_array_equal(z['rows'],prev['rows']);base=calibrate(prev[control['name']],control)
            reference+=moments(y[m],base[m]);reference_alt+=moments(y[alt],base[alt])
            for i,name in enumerate(names):
                p=z[name]
                for j,cfg in enumerate(grid):
                    pp=cfg['scale']*np.sign(p)*abs(p)**cfg['power'];totals[i,j]+=moments(y[m],pp[m]);alts[i,j]+=moments(y[alt],pp[alt])
    scores=score(totals);alternate=score(alts);floor=score(reference_alt);choices=[]
    for i,name in enumerate(names):
        eligible=alternate[i]>=floor[None,:]-1e-12
        if not np.all(eligible.any(0)):continue
        index=np.argmax(np.where(eligible,scores[i],-np.inf),axis=0)
        candidate=dict(name=name,scales=[grid[k]['scale'] for k in index],powers=[grid[k]['power'] for k in index],
          selection_target_scores=[float(scores[i,index[k],k]) for k in range(2)],alternate_selection_target_scores=[float(alternate[i,index[k],k]) for k in range(2)])
        candidate['selection_score']=float(np.mean(candidate['selection_target_scores']));choices.append(candidate)
    ref=float(score(reference).mean());best=max(choices,key=lambda c:c['selection_score']) if choices else None
    chosen=best if best and best['selection_score']>ref else dict(name='unchanged_control',selection_score=ref)
    config=dict(**chosen,candidates=choices,control=control,control_selection_score=ref,alternate_floor_per_target=floor.tolist(),
      selection_groups=groups.tolist(),selection_rule='468valid groups%4==2; one complete head state, global clipped WP; both targets every20 at least previous control',
      audit_rule='Settings saved before936odd audit groups; no refitting on selection or audit labels',
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('latent_selection_frozen',name=config['name'],score=config['selection_score'],reference_score=ref)
    return config


def audit(states,config):
    if config['name']=='unchanged_control':event('no_latent_readout_improvement');return
    net=FusionNet();net.load_state_dict(states[config['name']]);net.eval();engine=Extractor();groups=np.arange(1,1873,2);records=[];reader_box={}
    previous=None
    if config['control']['source']=='submission11':
        with np.load(ROOT/'runs/v11_joint/audit_moments.npz') as z:
            np.testing.assert_array_equal(groups,z['groups']);previous=z['moments'][:,:,0].copy()
    def prepare(g):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('valid')
        x,y,m=reader_box['reader'].read(int(g));assert not m[:99].any();alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
        rows=np.flatnonzero(m|alt);return x,y[rows],m[rows],alt[rows],rows
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,groups[0])
        for pos,g in enumerate(groups):
            x,y,m,alt,rows=future.result()
            if pos+1<len(groups):future=pool.submit(prepare,groups[pos+1])
            f,base=engine.extract(x,rows)
            with torch.no_grad():p=calibrate(net(torch.from_numpy(f),torch.from_numpy(base)).numpy(),config)
            record=[]
            for domain,keep in enumerate((m,alt)):
                candidate=moments(y[keep],p[keep]);public=moments(y[keep],base[keep]);control=public if previous is None else previous[pos,domain]
                np.testing.assert_allclose(public[:,:3],control[:,:3],atol=1e-8,rtol=0)
                record.append(np.stack((candidate,control,public)))
            records.append(record)
            if (pos+1)%16==0 or pos+1==len(groups):event('latent_frozen_audit',groups=pos+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);scores=score(values.sum(0));expected=json.loads((ROOT/'runs/v9_recurrent/audit_report.json').read_text())
    for domain,index in (('official',0),('every20',1)):
        np.testing.assert_allclose(scores[index,2],[expected[domain]['t0'],expected[domain]['t1']],atol=2e-7,rtol=0)
    rng=np.random.default_rng(120310);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    gain=scores[:,0].mean(1)-scores[:,1].mean(1);publicgain=scores[:,0].mean(1)-scores[:,2].mean(1)
    report=dict(candidate=config['name'],audit_sequences=len(groups),official=result(scores[0,0]),every20=result(scores[1,0]),
      previous_control=result(scores[0,1]),previous_control_every20=result(scores[1,1]),public_model9=result(scores[0,2]),public_model9_every20=result(scores[1,2]),
      official_gain_vs_control=float(gain[0]),every20_gain_vs_control=float(gain[1]),official_gain_vs_public9=float(publicgain[0]),every20_gain_vs_public9=float(publicgain[1]),
      paired_sequence_bootstrap_gain_interval95=ci[:,0].tolist(),every20_paired_sequence_bootstrap_gain_interval95=ci[:,1].tolist(),
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False,
      limitation='Supplied validation has been examined in earlier experiments; local gains do not prove a hidden/public score0.67.')
    report['quality_gate_passed']=bool(gain[0]>0 and gain[1]>=0 and publicgain[0]>0 and publicgain[1]>=0 and ci[0,0]>0)
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('latent_audit_complete',**report)


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    states=candidates();path=RUN/'frozen_selection.json';config=json.loads(path.read_text()) if path.exists() else select(states)
    if not (RUN/'audit_report.json').exists():audit(states,config)


if __name__=='__main__':main()
