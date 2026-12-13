"""Package a full-data improvement only after genuine streaming checks."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util
import json
from pathlib import Path
import shutil
import time
import zipfile
import numpy as np
import pyarrow.parquet as pq
import torch
from threadpoolctl import threadpool_limits
from submission3.helpers.refine_features import ROOT,RUN,initialize,prepare
from submission3.helpers.refine_train import ResidualHead
from submission3.helpers.refine_export import export_head,gru_source,dynamic_backbone
from submission2.helpers.fuse_readout import fuse
from submission2.helpers.improve_model import extract
from utils import DataPoint

def load_callback(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()

def package():
    torch.set_num_threads(1)
    threadpool_limits(1)
    transforms=initialize()
    state=torch.load(RUN/'training.pt',map_location='cpu',weights_only=False)
    report=json.loads((RUN/'validation_report.json').read_text())
    assert sorted(state['groups'])==list(range(10607)), 'Incomplete training'
    assert report['validation_sequences']==1873 and not report['pilot'], 'Incomplete validation'
    key=max(report['candidates'],key=lambda k:np.mean(report['candidates'][k]['selection']))
    result=report['candidates'][key]
    for split in ('full','audit'):
        assert np.mean(result[split])>np.mean(report['reference'][split]), f'No {split} improvement'
    scale=np.array([result[f't{k}']['scale'] for k in range(2)],np.float32)
    blend=np.array([result[f't{k}']['blend'] for k in range(2)],np.float32)
    stage=RUN/f'submission_{key}'
    stage.mkdir(exist_ok=True)
    shutil.copy2(ROOT/'submission3/helpers/refined_solution.py',stage/'solution.py')
    nonlinear=key in ('head','ema_h') or key.startswith('combo_')
    if nonlinear:
        head_key=key.removeprefix('combo_')
        head_transforms=dict(transforms)
        if key.startswith('combo_'):
            assert report['linear_training']['all_training_sequences']
            base_coef=np.empty((625,2),np.float32)
            with np.load(ROOT/'runs/uncompressed_v3/readouts.npz') as models:
                for k in range(2):
                    config=result[f't{k}']
                    lb=config['linear_blend']
                    source=config['source'].removeprefix('linear_')
                    base_coef[:,k]=((1-lb)*transforms['coef'][:,k]+lb*models[source][:,k])*config['linear_scale']
            head_transforms['coef']=base_coef
        export_head(state[head_key],head_transforms,stage/'model.onnx',blend,scale)
        np.save(stage/'projection.npy',transforms['projection'])
        head=ResidualHead().eval()
        head.load_state_dict(state[head_key])
        def batch_prediction(data):
            predictions=[]
            with torch.no_grad():
                for start in range(0,20000,4096):
                    predictions.append(head(torch.from_numpy(data['features'][start:start+4096])).numpy())
            reference=data['reference']
            if key.startswith('combo_'):
                reference=data['raw_features']@base_coef
            return (reference+np.concatenate(predictions)*blend)*scale
    elif key.startswith('linear_'):
        assert report['linear_training']['all_training_sequences']
        with np.load(ROOT/'runs/uncompressed_v3/readouts.npz') as models:
            coef=np.empty((625,2),np.float32)
            for k in range(2):
                source=result[f't{k}'].get('source',key).removeprefix('linear_')
                coef[:,k]=((1-blend[k])*transforms['coef'][:,k]+blend[k]*models[source][:,k])*scale[k]
        fuse(ROOT/'baseline/baseline.onnx',stage/'model.onnx',coef)
        def batch_prediction(data):
            return data['raw_features']@coef
    else:
        assert sorted(state.get('gru_groups',[]))==list(range(10607)), 'GRU pilot cannot be submitted as full-data training'
        interpolation=float(key.rsplit('_',1)[1])
        source=gru_source(state['ema_g'],RUN/'chosen_gru.onnx',interpolation)
        fuse(source,stage/'model.onnx',transforms['coef']*scale)
        session=dynamic_backbone(source)
        def batch_prediction(data):
            f,_=extract(session,data['x'])
            return (f@transforms['coef'])*scale
    callback=load_callback(stage/'solution.py','refined_candidate')
    old=load_callback(ROOT/'runs/temporal_readout/submission/solution.py','previous_candidate')
    timings={'candidate':[],'previous':[]}
    differences=[]
    samples=[]
    for group in (0,1):
        data=prepare(group,ROOT/'datasets/valid.parquet',transforms,False)
        expected=batch_prediction(data)
        actual=np.zeros((20000,2),np.float32)
        for name,model in [('candidate',callback),('previous',old)]:
            start=time.perf_counter()
            for step,x in enumerate(data['x']):
                value=model.predict(DataPoint(group,step,step>=99,x))
                if step<99:
                    assert value is None
                else:
                    assert value.shape==(2,) and np.isfinite(value).all()
                    if name=='candidate': actual[step]=value
            timings[name].append(time.perf_counter()-start)
        np.testing.assert_allclose(actual[99:],expected[99:],rtol=2e-4,atol=2e-4)
        differences.append(float(np.max(np.abs(actual[99:]-expected[99:]))))
        samples.append((data['x'],actual))
    for step,x in enumerate(samples[0][0][:1000]):
        value=callback.predict(DataPoint(0,step,step>=99,x))
        if step>=99: np.testing.assert_array_equal(value,samples[0][1][step])
    timing={k:sum(v)/40000*1e6 for k,v in timings.items()}
    verification={'rows_checked':40000,'max_batch_stream_error':max(differences),
                  'warmup_reset_determinism':'passed','microseconds_per_row':timing,
                  'relative_time_vs_06504_model':timing['candidate']/timing['previous'],
                  'runtime_note':'Local Windows estimate. Hidden platform runtime is not measured.'}
    (stage/'verification.json').write_text(json.dumps(verification,indent=2))
    training=(report['linear_training'] if key.startswith('linear_') else
              json.loads((RUN/'training_coverage.json').read_text()))
    method=('Uncompressed full-data weighted ridge temporal readout of the frozen supplied GRU' if key.startswith('linear_') else
            'Frozen supplied GRU plus trained nonlinear temporal residual head' if nonlinear else
            'Upper GRU fine-tuned with reference previous states and validated by true autoregressive rollout')
    metadata={'training':training,'candidate':key,
              'validation':report,'previous_public_score':.6504,'new_public_score':'unknown',
              'method':method}
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    output=ROOT/'submission.zip'
    # The known leaderboard result always remains available separately.
    assert (ROOT/'submission_06504.zip').exists()
    temp=RUN/'submission_verified.zip'
    names=['solution.py','model.onnx','MODEL.json','verification.json']
    if nonlinear: names.append('projection.npy')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in names: archive.write(stage/name,name)
    assert temp.stat().st_size<20000000
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
        assert 'solution.py' in archive.namelist()
    shutil.copy2(temp,output)
    summary={'selected':key,'validation':result,'reference':report['reference'],
             'verification':verification,'zip_bytes':output.stat().st_size,'zip':str(output)}
    (RUN/'final_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': package()
