"""Choose one fast nonlinear head on468groups; audit936only after freezing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission14.helpers.core import *
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from submission10.helpers.fast_calibration import calibration_moments
GRID=[(s,p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
BLENDS=(.125,.25,.5,1.)


def control():
    path=RUN/'control.json'
    if path.exists():return json.loads(path.read_text())
    c=dict(source='submission9',scales=[1.,1.],powers=[1.,1.],public_score=.65484)
    audit=ROOT/'runs/v13_boost/audit_report.json'
    if audit.exists() and json.loads(audit.read_text()).get('quality_gate_passed'):
        cfg=json.loads((ROOT/'runs/v13_boost/frozen_selection.json').read_text())
        assert all(v['blend']==0 for v in cfg['targets'])
        c=dict(source='submission13_calibration',scales=[v['scale'] for v in cfg['targets']],powers=[v['power'] for v in cfg['targets']],public_score=None)
    path.write_text(json.dumps(c,indent=2));return c


def cache(states):
    folder=RUN/'selection_cache';folder.mkdir(exist_ok=True);digest=hashlib.sha256()
    for name,state in states.items():
        digest.update(name.encode())
        for k,v in state.items():digest.update(k.encode());digest.update(v.numpy().tobytes())
    fingerprint=digest.hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,candidates=list(states)),indent=2))
    groups=list(range(2,1873,4));missing=[g for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    encoder=Encoder();reader=Reader('valid');nets={}
    for name,state in states.items():m=Head();m.load_state_dict(state);m.eval();nets[name]=m
    start=time.perf_counter()
    for i,g in enumerate(missing):
        with np.load(ROOT/f'runs/v13_boost/selection_features/{g:05d}.npz') as z:
            rows=z['rows'].astype(np.int64);base=z['base'];result={k:z[k] for k in ('y','scored','alternate','rows','base')}
        x,y,mask=reader.read(g);np.testing.assert_array_equal(y[rows],result['y']);np.testing.assert_array_equal(mask[rows],result['scored'])
        f=encoder.extract(x,rows);ff=torch.from_numpy(f);bb=torch.from_numpy(base)
        with torch.no_grad():
            for name,net in nets.items():result[name]=net(ff,bb).numpy().copy()
        path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,path)
        if (i+1)%16==0 or i+1==len(missing):event('fast_head_selection_predictions',groups=len(groups)-len(missing)+i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    return folder


def select(states):
    folder=cache(states);ctrl=control();names=list(states);groups=range(2,1873,4)
    definitions=[dict(unchanged_target=True,blend=0.,scale=None,power=None)]+[dict(unchanged_target=False,blend=a,scale=s,power=p) for a in BLENDS for s,p in GRID]
    totals=np.zeros((len(names),len(definitions),2,6));alternate=np.zeros_like(totals);reference=np.zeros((2,6));refalt=np.zeros_like(reference)
    for index,g in enumerate(groups):
        with np.load(folder/f'{g:05d}.npz') as z:
            y=z['y'];mask=z['scored'];alt=z['alternate'];base=z['base'];previous=calibrate(base,ctrl)
            rm=moments(y[mask],previous[mask]);am=moments(y[alt],previous[alt]);reference+=rm;refalt+=am
            for i,name in enumerate(names):
                totals[i,0]+=rm;alternate[i,0]+=am;delta=z[name]-base
                for j,blend in enumerate(BLENDS):
                    pp=(base+blend*delta).astype(np.float32);mm=calibration_moments(y,pp,mask,alt);begin=1+j*15
                    totals[i,begin:begin+15]+=mm[0];alternate[i,begin:begin+15]+=mm[1]
        if (index+1)%32==0:event('fast_head_calibration',groups=index+1,total=len(groups))
    scores=score(totals);alts=score(alternate);ref=score(reference);floor=score(refalt);choices=[]
    for i,name in enumerate(names):
        eligible=(alts[i,:,0,None]+alts[i,None,:,1])/2>=floor.mean()-1e-12;eligible[0,0]=False
        objective=(scores[i,:,0,None]+scores[i,None,:,1])/2;index=np.unravel_index(np.argmax(np.where(eligible,objective,-np.inf)),eligible.shape)
        if not eligible[index]:continue
        cfg=dict(name=name,targets=[dict(**definitions[index[k]],target=k,selection_score=float(scores[i,index[k],k]),alternate_selection_score=float(alts[i,index[k],k])) for k in range(2)])
        for k,t in enumerate(cfg['targets']):
            if t['unchanged_target']:t['scale']=ctrl['scales'][k];t['power']=ctrl['powers'][k]
        cfg['selection_score']=float(np.mean([v['selection_score'] for v in cfg['targets']]));choices.append(cfg)
    best=max(choices,key=lambda d:d['selection_score']) if choices else None
    selected=best if best and best['selection_score']>ref.mean()+1e-8 else dict(name='unchanged_control',selection_score=float(ref.mean()))
    config=dict(**selected,control=ctrl,candidates=choices,control_selection_score=float(ref.mean()),control_target_scores=ref.tolist(),control_alternate_target_scores=floor.tolist(),
      selection_rule='One complete head state, target-specific shrinkage/calibration; all468valid%4==2; official mean maximized subject to mean every20 at least fixedcontrol; both-target-zero correction excluded',
      fitting_rule='640originalfit+469validfit%4==0;644096seeded rows; frozen independent spectral96channel encoder; current568features everyrow',
      audit_rule='Freeze settings before936odd groups; no audit-based model or coefficient changes',public_score=None,requested_public_score=.67,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2));event('fast_head_selection_frozen',name=config['name'],selection_score=config['selection_score'],reference_score=float(ref.mean()));return config


def apply(raw,base,config):
    blend=np.asarray([v['blend'] for v in config['targets']],np.float32);p=(base+blend*(raw-base)).astype(np.float32)
    return calibrate(p,dict(scales=[v['scale'] for v in config['targets']],powers=[v['power'] for v in config['targets']]))


def audit(states,config):
    if config['name']=='unchanged_control':event('no_fast_head_improvement');return
    from submission12.helpers.core import Extractor
    encoder=Encoder();forecaster=Extractor();head=Head();head.load_state_dict(states[config['name']]);head.eval();readers={};groups=np.arange(1,1873,2);records=[];start=time.perf_counter()
    def prepare(g):
        torch.set_flush_denormal(True)
        if 'reader' not in readers:readers['reader']=Reader('valid')
        x,y,m=readers['reader'].read(int(g));alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(m|alt)
        return x,y[rows],m[rows],alt[rows],rows
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(prepare,groups[0])
        for i,g in enumerate(groups):
            x,y,m,alt,rows=future.result()
            if i+1<len(groups):future=pool.submit(prepare,groups[i+1])
            f=encoder.extract(x,rows);_,base=forecaster.extract(x,rows)
            with torch.no_grad():raw=head(torch.from_numpy(f),torch.from_numpy(base)).numpy()
            p=apply(raw,base,config);previous=calibrate(base,config['control'])
            records.append([[moments(y[keep],q[keep]) for q in (p,previous,base)] for keep in (m,alt)])
            if (i+1)%16==0 or i+1==len(groups):event('fast_head_frozen_audit',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);scores=score(values.sum(0));rng=np.random.default_rng(142250);draws=[]
    for _ in range(2000):
        ss=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(ss[:,0].mean(1)-ss[:,1].mean(1))
    ci=np.quantile(draws,[.025,.975],axis=0);gain=scores[:,0].mean(1)-scores[:,1].mean(1);publicgain=scores[:,0].mean(1)-scores[:,2].mean(1)
    old=json.loads((ROOT/'runs/v9_recurrent/audit_report.json').read_text())
    for domain,j in (('official',0),('every20',1)):np.testing.assert_allclose(scores[j,2],[old[domain]['t0'],old[domain]['t1']],atol=2e-7,rtol=0)
    def result(s):return dict(t0=float(s[0]),t1=float(s[1]),weighted_pearson=float(s.mean()))
    report=dict(official=result(scores[0,0]),every20=result(scores[1,0]),previous_control=result(scores[0,1]),previous_control_every20=result(scores[1,1]),
      public_model9=result(scores[0,2]),public_model9_every20=result(scores[1,2]),official_gain_vs_control=float(gain[0]),every20_gain_vs_control=float(gain[1]),
      official_gain_vs_public9=float(publicgain[0]),every20_gain_vs_public9=float(publicgain[1]),paired_sequence_bootstrap_gain_interval95=ci[:,0].tolist(),
      every20_paired_sequence_bootstrap_gain_interval95=ci[:,1].tolist(),audit_sequences=len(groups),
      quality_gate_passed=bool(gain[0]>0 and gain[1]>=0 and publicgain[0]>0 and publicgain[1]>=0 and ci[0,0]>0),
      known_public_baseline=.65484,public_score=None,requested_public_score=.67,requested_score_verified=False,
      limitation='Repeatedly examined supplied validation; a local gain does not verify hidden/public0.67')
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values);(RUN/'audit_report.json').write_text(json.dumps(report,indent=2));event('fast_head_audit_complete',**report)


if __name__=='__main__':
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    states=candidates();path=RUN/'frozen_selection.json';cfg=json.loads(path.read_text()) if path.exists() else select(states)
    if not (RUN/'audit_report.json').exists():audit(states,cfg)
