"""Freeze whole-model settings on468 sequences, then audit936 odd groups."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission11.helpers.core import *
import json,time,hashlib,threading,gc
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from submission8.helpers.data import Reader,normalizer,features
from submission8.helpers.model import TemporalNet
from submission8.helpers.evaluate import moments,score,calibrate


def status(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    path=RUN/'evaluation_status.json';tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path)
    print(json.dumps(d),flush=True)


def candidates():
    result={};last=None
    for epoch in range(1,5):
        s=torch.load(RUN/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)
        result[f'pass{epoch}_model']=s['model'];result[f'pass{epoch}_ema']=s['ema'];last=s
    result['pass4_half']={k:.5*last['initial'][k]+.5*last['model'][k] for k in last['model']}
    return result,last['initial']


def recurrent_session(w):
    import onnxruntime as ort
    from onnx import helper,TensorProto,numpy_helper
    initializers=[]
    for layer in (0,1):
        for kind in ('w','r','b'):initializers.append(numpy_helper.from_array(w[f'{kind}{layer}'][None],f'{kind}{layer}'))
    initializers.append(numpy_helper.from_array(np.array([1],np.int64),'axis'))
    nodes=[helper.make_node('GRU',['x','w0','r0','b0','','s0'],['h0','end0'],hidden_size=128,linear_before_reset=1),
           helper.make_node('Squeeze',['h0','axis'],['lower']),
           helper.make_node('GRU',['lower','w1','r1','b1','','s1'],['h1','end1'],hidden_size=128,linear_before_reset=1)]
    graph=helper.make_graph(nodes,'joint_two_grus',[
        helper.make_tensor_value_info('x',TensorProto.FLOAT,['steps',1,112]),
        helper.make_tensor_value_info('s0',TensorProto.FLOAT,[1,1,128]),
        helper.make_tensor_value_info('s1',TensorProto.FLOAT,[1,1,128])],
        [helper.make_tensor_value_info(name,TensorProto.FLOAT,['steps',1,1,128]) for name in ('h0','h1')],initializers)
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=8)
    opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0');opts.add_session_config_entry('session.set_denormal_as_zero','1')
    return ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])


def numpy_head(model):
    result={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    return result


def gru_readout(h1,f,w):
    a=f[:,66:74];base=h1@w['backbone.base_w'].T+w['backbone.base_b']
    dynamic=np.column_stack((h1,(a[:,:,None]*base[:,None]).reshape(len(h1),16),h1*h1))
    p=f[:,:2]+dynamic@w['backbone.dynamic_coef'].T
    l0=np.maximum(f[:,2:66]+dynamic@w['backbone.dynamic_head'].T,0)
    l1=np.maximum(l0@w['backbone.head1'].T+w['backbone.bias1'],0)
    p+=l1@w['backbone.head2'].T+w['backbone.bias2']
    return p.astype(np.float32)


def readout(h0,h1,f,tcn,w):
    a=f[:,66:74];p=gru_readout(h1,f,w)
    raw=np.column_stack((p,tcn))@w['combine_weight'].T+w['combine_bias']
    context=np.column_stack((h0,h1,a,tcn))
    hidden=np.maximum(context@w['adapt.0.weight'].T+w['adapt.0.bias'],0)
    return (raw+hidden@w['adapt.3.weight'].T+w['adapt.3.bias']).astype(np.float32)


def predict(x,f,tcn,rows,session,head):
    torch.set_flush_denormal(True)
    z=np.zeros((1,1,128),np.float32)
    h0,h1=session.run(['h0','h1'],{'x':x[:,None],'s0':z,'s1':z})
    return readout(h0[rows,0,0],h1[rows,0,0],f[rows],tcn,head)


def check_implementation():
    torch.manual_seed(110106);model=JointNet();model.eval()
    with torch.no_grad():model.adapt[-1].weight.normal_(std=.02);model.adapt[-1].bias.normal_(std=.02)
    reader=Reader('valid');x,_,_=reader.read(0);x=x[:1500]
    f=fixed_features(x);tcn=np.random.default_rng(110106).normal(size=(len(x),2)).astype(np.float32)
    z=torch.zeros(1,1,128)
    with torch.no_grad():expected=model(torch.from_numpy(x[None]),(z,z),torch.from_numpy(f[None]),torch.from_numpy(tcn[None]))[0].numpy()[0]
    actual=predict(x,f,tcn,np.arange(len(x)),recurrent_session(model.export_grus()),numpy_head(model))
    error=float(abs(actual-expected).max());assert error<5e-5,error
    (RUN/'readout_implementation_check.json').write_text(json.dumps(dict(nonzero_adaptation_head_test=True,rows=len(x),max_error=error),indent=2))
    status('joint_onnx_numpy_verified',max_error=error)


LOCAL=threading.local()
def prepare(group,cnn=None,norm=None):
    torch.set_flush_denormal(True)
    if not hasattr(LOCAL,'reader'):LOCAL.reader=Reader('valid')
    x,y,mask=LOCAL.reader.read(int(group));f=fixed_features(x)
    alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0);rows=np.flatnonzero(mask|alt)
    if cnn is None:
        with np.load(ROOT/f'runs/v8_tcn/selection_cache/{int(group):05d}.npz') as z:
            np.testing.assert_array_equal(z['rows'],rows)
            np.testing.assert_array_equal(z['y'],y[rows]);tcn=z['adapt_epoch1_model']
    else:
        with torch.no_grad():tcn=cnn(torch.from_numpy(features(x,norm)[None]))[0].numpy()[0,rows].copy()
    return x,y[rows],mask[rows],alt[rows],rows,f,tcn


def selection_predictions(states):
    groups=np.arange(2,1873,4);folder=RUN/'selection_cache';folder.mkdir(exist_ok=True)
    digest=hashlib.sha256()
    for name,state in states.items():
        digest.update(name.encode())
        for key,value in state.items():digest.update(key.encode());digest.update(value.numpy().tobytes())
    fingerprint=digest.hexdigest();manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,candidates=list(states)),indent=2))
    missing=[int(g) for g in groups if not (folder/f'{g:05d}.npz').exists()]
    if not missing:return folder
    models={};sessions={};heads={}
    for name,state in states.items():
        model=JointNet();model.load_state_dict(state);model.eval()
        sessions[name]=recurrent_session(model.export_grus());heads[name]=numpy_head(model)
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool,ThreadPoolExecutor(max_workers=1) as prep:
        next_data=prep.submit(prepare,missing[0])
        for pos,g in enumerate(missing):
            x,y,mask,alt,rows,f,tcn=next_data.result()
            if pos+1<len(missing):next_data=prep.submit(prepare,missing[pos+1])
            pending={name:pool.submit(predict,x,f,tcn,rows,sessions[name],heads[name]) for name in states}
            result=dict(y=y,scored=mask,alternate=alt,rows=rows.astype(np.int16),tcn=tcn)
            for name,future in pending.items():result[name]=future.result()
            with np.load(ROOT/f'runs/v9_recurrent/selection_cache/{g:05d}.npz') as z:
                np.testing.assert_array_equal(z['rows'],rows)
                old_gru=z['pass2_model']
            with np.load(BASE/'stack.npz') as z:
                result['public_control_raw']=np.column_stack((old_gru,tcn))@z['coef'].T+z['bias']
            path=folder/f'{g:05d}.npz';tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**result);os.replace(tmp,path)
            if (pos+1)%16==0 or pos+1==len(missing):
                elapsed=time.perf_counter()-start
                status('joint_selection_predictions',sequences=len(groups)-len(missing)+pos+1,total=len(groups),seconds=round(elapsed,1),
                       remaining_minutes=round(elapsed/(pos+1)*(len(missing)-pos-1)/60,1))
    return folder


def select(states):
    folder=selection_predictions(states);groups=np.arange(2,1873,4);names=list(states)
    grid=[dict(scale=s,power=p) for s in (.5,.75,1.,1.25,1.5) for p in (.85,1.,1.15)]
    totals=np.zeros((len(names),len(grid),2,6));alts=np.zeros_like(totals);ref=np.zeros((2,6));refalt=np.zeros_like(ref)
    with np.load(BASE/'stack.npz') as z:ref_config=dict(scales=z['scales'],powers=z['powers'])
    for g in groups:
        with np.load(folder/f'{g:05d}.npz') as d:
            y=d['y'];mask=d['scored'];alt=d['alternate'];p=calibrate(d['public_control_raw'],ref_config)
            ref+=moments(y[mask],p[mask]);refalt+=moments(y[alt],p[alt])
            for i,name in enumerate(names):
                raw=d[name]
                for j,cfg in enumerate(grid):
                    pp=cfg['scale']*np.sign(raw)*abs(raw)**cfg['power']
                    totals[i,j]+=moments(y[mask],pp[mask]);alts[i,j]+=moments(y[alt],pp[alt])
    scores=score(totals);alternate=score(alts);floor=score(refalt);candidates=[]
    for i,name in enumerate(names):
        eligible=alternate[i]>=floor[None,:]-1e-12
        if not np.all(eligible.any(0)):continue
        choices=np.argmax(np.where(eligible,scores[i],-np.inf),axis=0)
        result=dict(name=name,scales=[grid[j]['scale'] for j in choices],powers=[grid[j]['power'] for j in choices],
            selection_target_scores=[float(scores[i,choices[k],k]) for k in range(2)],
            alternate_selection_target_scores=[float(alternate[i,choices[k],k]) for k in range(2)])
        result['selection_score']=float(np.mean(result['selection_target_scores']));candidates.append(result)
    public_score=float(score(ref).mean())
    best=max(candidates,key=lambda d:d['selection_score']) if candidates else None
    chosen=best if best and best['selection_score']>public_score else dict(name='public_control',scales=ref_config['scales'].tolist(),powers=ref_config['powers'].tolist(),selection_score=public_score)
    config=dict(**chosen,candidates=candidates,public_control_selection_score=public_score,
      public_control_target_scores=score(ref).tolist(),alternate_floor_per_target=floor.tolist(),
      selection_groups=groups.tolist(),selection_rule='468 complete valid groups%4==2; fixed public9 reference; each target every20 floor at public9; one whole trained model; settings frozen before audit',
      audit_rule='All936 odd valid groups after this file is written',public_score=None,requested_public_score=.67,requested_score_verified=False)
    (RUN/'frozen_selection.json').write_text(json.dumps(config,indent=2))
    status('joint_selection_frozen',name=config['name'],score=config['selection_score'],public_control_score=public_score)
    return config


def audit(states,initial,config):
    if config['name']=='public_control':status('no_joint_improvement');return None
    models=[];sessions=[];heads=[]
    for state in (states[config['name']],initial):
        model=JointNet();model.load_state_dict(state);model.eval()
        sessions.append(recurrent_session(model.export_grus()));heads.append(numpy_head(model))
    cnn=TemporalNet();cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',weights_only=False,map_location='cpu')['model']);cnn.eval()
    norm=normalizer()
    with np.load(BASE/'stack.npz') as z:reference_config=dict(scales=z['scales'],powers=z['powers'])
    groups=np.arange(1,1873,2);records=[];start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as prep,ThreadPoolExecutor(max_workers=2) as inference:
        pending={int(g):prep.submit(prepare,int(g),cnn,norm) for g in groups[:2]}
        for pos,g in enumerate(groups):
            x,y,mask,alt,rows,f,tcn=pending.pop(int(g)).result()
            if pos+2<len(groups):
                h=int(groups[pos+2]);pending[h]=prep.submit(prepare,h,cnn,norm)
            calls=[inference.submit(predict,x,f,tcn,rows,sessions[i],heads[i]) for i in range(2)]
            preds=[calibrate(calls[0].result(),config),calibrate(calls[1].result(),reference_config)]
            records.append([np.stack([moments(y[keep],p[keep]) for p in preds]) for keep in (mask,alt)])
            if (pos+1)%16==0 or pos+1==len(groups):
                status('joint_frozen_audit',sequences=pos+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    values=np.asarray(records);scores=score(values.sum(0));rng=np.random.default_rng(110105);draws=[]
    for _ in range(2000):
        s=score(values[rng.integers(0,len(values),len(values))].sum(0));draws.append(s[:,0].mean(1)-s[:,1].mean(1))
    ci=np.quantile(np.asarray(draws),[.025,.975],axis=0)
    def result(v):return dict(t0=float(v[0]),t1=float(v[1]),weighted_pearson=float(v.mean()))
    # Check the public reference matches its previously independently audited
    # values before trusting any candidate gain in the new validation code.
    expected=json.loads((ROOT/'runs/v9_recurrent/audit_report.json').read_text())
    np.testing.assert_allclose(scores[0,1],[expected['official']['t0'],expected['official']['t1']],atol=2e-7,rtol=0)
    report=dict(candidate=config['name'],audit_sequences=len(groups),official=result(scores[0,0]),every20=result(scores[1,0]),
       public_model9=result(scores[0,1]),public_model9_every20=result(scores[1,1]),
       official_gain_vs_public_model9=float(scores[0,0].mean()-scores[0,1].mean()),
       every20_gain_vs_public_model9=float(scores[1,0].mean()-scores[1,1].mean()),
       paired_sequence_bootstrap_gain_interval95=ci[:,0].tolist(),every20_paired_sequence_bootstrap_gain_interval95=ci[:,1].tolist(),
       known_public_baseline=.65484,public_leaderboard_score=None,requested_public_score=.67,requested_score_verified=False,
       limitation='Supplied validation has been examined in earlier experiments; local gain does not establish hidden/public score.')
    report['quality_gate_passed']=bool(report['official_gain_vs_public_model9']>0 and report['every20_gain_vs_public_model9']>=0 and ci[0,0]>0)
    np.savez(RUN/'audit_moments.npz',groups=groups,moments=values)
    (RUN/'audit_report.json').write_text(json.dumps(report,indent=2));status('joint_audit_complete',**report)
    return report


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);threadpool_limits(limits=1)
    check_implementation()
    states,initial=candidates();path=RUN/'frozen_selection.json'
    config=json.loads(path.read_text()) if path.exists() else select(states)
    if not (RUN/'audit_report.json').exists():audit(states,initial,config)


if __name__=='__main__':main()
