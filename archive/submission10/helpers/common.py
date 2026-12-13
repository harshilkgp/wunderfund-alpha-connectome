"""Frozen controls and reproducible spectral candidate definitions."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,hashlib,time,threading
import numpy as np
import torch
from submission10.helpers.model import SpectralNet
from submission10.helpers.data import RUN,Reader,features,normalizer
from submission8.helpers.evaluate import moments,score,calibrate
from submission11.helpers.core import JointNet,fixed_features
from submission11.helpers.evaluate import candidates as joint_candidates,recurrent_session,numpy_head,readout,gru_readout
PUBLIC=ROOT/'submission9'


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    path=RUN/'evaluation_status.json';tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path)
    print(json.dumps(d),flush=True)


def candidates():
    states={};config=None
    for epoch in (1,2):
        s=torch.load(RUN/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)
        config=s['config']
        for name in ('model','ema'):states[f'epoch{epoch}_{name}']=s[name]
    states['averaged_weights']={k:.25*states['epoch1_model'][k]+.75*states['epoch2_model'][k] for k in states['epoch2_model']}
    for epoch in (1,2):
        path=RUN/f'adapt_epoch_{epoch}.pt'
        if path.exists():
            s=torch.load(path,map_location='cpu',weights_only=False);assert s['config']==config
            for name in ('model','ema'):states[f'adapt_epoch{epoch}_{name}']=s[name]
    for path in sorted(RUN.glob('refit_ridge*_fraction*.pt')):
        s=torch.load(path,map_location='cpu',weights_only=False);assert s['config']==config;states[path.stem]=s['model']
    return states,config


def freeze_control():
    path=RUN/'control.json'
    if path.exists():return json.loads(path.read_text())
    control=dict(source='submission9',path=str(PUBLIC),public_score=.65484)
    outcome=ROOT/'runs/v11_joint/final_outcome.json'
    if outcome.exists():
        result=json.loads(outcome.read_text())
        if result.get('quality_gate_passed') and result.get('local_runtime_screen_passed'):
            control.update(source='submission11',path=str(ROOT/'submission11'),public_score=None,
                           joint_state=json.loads((ROOT/'runs/v11_joint/frozen_selection.json').read_text())['name'])
    outcome=ROOT/'runs/v12_latent/final_outcome.json'
    if outcome.exists():
        result=json.loads(outcome.read_text())
        if result.get('quality_gate_passed') and result.get('local_runtime_screen_passed'):
            control=dict(source='submission12',path=str(ROOT/'submission12'),public_score=None,
              fusion_state=json.loads((ROOT/'runs/v12_latent/frozen_selection.json').read_text())['name'])
    root=Path(control['path']);filename={'submission9':'stack.npz','submission11':'joint_weights.npz','submission12':'fusion_weights.npz'}[control['source']]
    with np.load(root/filename) as z:control['calibration']={k:z[k].tolist() for k in ('scales','powers')}
    control['fingerprint']=hashlib.sha256((root/filename).read_bytes()+(root/'legacy_weights.npz').read_bytes()).hexdigest()
    control['rule']='Prefer latent12, then joint11, only after frozen audit AND runtime passed; otherwise actual public9. Frozen before spectral selection/audit.'
    path.write_text(json.dumps(control,indent=2));return control


def selection_bases(group,rows,y,control):
    with np.load(ROOT/f'runs/v8_tcn/selection_cache/{group:05d}.npz') as z:
        np.testing.assert_array_equal(z['rows'],rows);np.testing.assert_array_equal(z['y'],y);tcn=z['adapt_epoch1_model']
    with np.load(ROOT/f'runs/v9_recurrent/selection_cache/{group:05d}.npz') as z:
        np.testing.assert_array_equal(z['rows'],rows);np.testing.assert_array_equal(z['y'],y);gru=z['pass2_model']
    if control['source']=='submission12':
        with np.load(ROOT/f'runs/v12_latent/selection_cache/{group:05d}.npz') as z:
            np.testing.assert_array_equal(z['rows'],rows);np.testing.assert_array_equal(z['y'],y);raw=z[control['fusion_state']]
    elif control['source']=='submission11':
        with np.load(ROOT/f'runs/v11_joint/selection_cache/{group:05d}.npz') as z:
            np.testing.assert_array_equal(z['rows'],rows);raw=z[control['joint_state']]
    else:
        with np.load(PUBLIC/'stack.npz') as z:raw=np.column_stack((gru,tcn))@z['coef'].T+z['bias']
    return dict(control_spectral=calibrate(raw,control['calibration']),gru_spectral=gru,tcn_spectral=tcn)


class Forecasters:
    """Full-sequence causal reference for the selected control and public model9."""
    def __init__(self,control):
        self.control=control
        if control['source'] in ('submission9','submission12'):
            from submission12.helpers.core import Extractor,FusionNet,candidates as fusion_candidates
            self.fusion_engine=Extractor();self.fusion_net=None
            if control['source']=='submission12':
                self.fusion_net=FusionNet();self.fusion_net.load_state_dict(fusion_candidates()[control['fusion_state']]);self.fusion_net.eval()
            return
        from submission8.helpers.model import TemporalNet
        from submission8.helpers.data import normalizer as cnn_normalizer
        self.cnn_norm=cnn_normalizer();self.cnn=TemporalNet()
        self.cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)['model']);self.cnn.eval()
        public=JointNet();public.eval();self.public_session=recurrent_session(public.export_grus());self.public_head=numpy_head(public)
        self.control=control;self.selected_session=None
        if control['source']=='submission11':
            selected=JointNet();states,_=joint_candidates();selected.load_state_dict(states[control['joint_state']]);selected.eval()
            self.selected_session=recurrent_session(selected.export_grus());self.selected_head=numpy_head(selected)
        with np.load(PUBLIC/'stack.npz') as z:self.public_calib={k:z[k] for k in ('scales','powers')}

    def predict(self,x,rows):
        if hasattr(self,'fusion_engine'):
            f,public=self.fusion_engine.extract(x,rows)
            chosen=public
            if self.fusion_net is not None:
                with torch.no_grad():chosen=calibrate(self.fusion_net(torch.from_numpy(f),torch.from_numpy(public)).numpy(),self.control['calibration'])
            return dict(control_spectral=chosen,gru_spectral=f[:,-4:-2],tcn_spectral=f[:,-2:]),public
        from submission8.helpers.data import features as cnn_features
        torch.set_flush_denormal(True);fixed=fixed_features(x)[rows]
        with torch.no_grad():tcn=self.cnn(torch.from_numpy(cnn_features(x,self.cnn_norm)[None]))[0].numpy()[0,rows].copy()
        zeros=np.zeros((1,1,128),np.float32)
        def hidden(session):return [h[rows,0,0] for h in session.run(['h0','h1'],{'x':x[:,None],'s0':zeros,'s1':zeros})]
        h0,h1=hidden(self.public_session);gru=gru_readout(h1,fixed,self.public_head)
        raw=readout(h0,h1,fixed,tcn,self.public_head);public=calibrate(raw,self.public_calib)
        if self.selected_session is not None:
            h0,h1=hidden(self.selected_session)
            chosen=calibrate(readout(h0,h1,fixed,tcn,self.selected_head),self.control['calibration'])
        else:chosen=public
        return dict(control_spectral=chosen,gru_spectral=gru,tcn_spectral=tcn),public
