"""Package only a complete, validated improved first-layer temporal readout."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import argparse,ast,hashlib,importlib.util,json,shutil,time,zipfile
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission6.helpers.features import extract
from utils import DataPoint,FEATURE_COLUMNS
RUN=ROOT/'runs/rich_v6'

def load(stage,label):
    sys.path.insert(0,str(stage));sys.modules.pop('encoder',None)
    spec=importlib.util.spec_from_file_location(label,stage/'solution.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.pop(0)
    return module.PredictionModel()

def package(name,final=False,family='rich'):
    global RUN
    RUN=ROOT/('runs/adapt_v6' if family=='adapt' else 'runs/rich_v6')
    threadpool_limits(1)
    training=json.loads((RUN/f'{name}_training.json').read_text())
    report=json.loads((RUN/f'{name}_report.json').read_text())
    if final:
        if family=='adapt':
            assert training['training_valid_groups']==list(range(0,1873,4))
            assert report['validation_sequences']==1404 and report['training_groups_excluded']
            assert report['scores']['heldout_combined']['gain']>0 and report['scores']['audit']['gain']>0
        else:
            assert training['all_training_sequences'] and training['training_sequences']==10607
            assert report['validation_sequences']==1873
            assert report['scores']['full']['gain']>0 and report['scores']['audit']['gain']>0
    stage=RUN/f'{name}_submission';stage.mkdir(exist_ok=True)
    params=report['targets'];coef=np.empty((707,2),np.float32)
    with np.load(RUN/f'{name}_readouts.npz') as p:
        for k,c in enumerate(params):coef[:,k]=p[c['source']][:,k]
    np.savez(stage/'readout.npz',coef=coef,blends=np.array([c['blend'] for c in params],np.float32),
             powers=np.array([c['power'] for c in params],np.float32),scales=np.array([c['scale'] for c in params],np.float32))
    # Linear projections commute with EMA updates. Fold the correction into
    # the existing readout and project 336 EMA states down to six scalar states.
    with np.load(ROOT/'runs/selection_v4/submission4_compiled/weights.npz') as p:
        weights={key:p[key].copy() for key in p.files}
    correction=coef.T*np.array([c['blend'] for c in params],np.float32)[:,None]
    mix=np.eye(2,dtype=np.float32)+correction[:,1:3]
    folded=np.zeros((2,929),np.float32)
    folded[:,:625]=mix@weights['coef']
    folded[:,673:801]=correction[:,3:131];folded[:,801:929]=correction[:,131:259]
    weights['coef']=folded
    weights['head2']=mix@weights['head2'];weights['bias2']=mix@weights['bias2']+correction[:,0]
    weights['projection']=np.concatenate([weights['projection'],correction[:,259:371],correction[:,371:483],
                                          correction[:,483:595],correction[:,595:707]],axis=0)
    weights['powers']=np.array([c['power'] for c in params],np.float32)
    weights['scales']=np.array([c['scale'] for c in params],np.float32)
    np.savez(stage/'weights.npz',**weights)
    source=(ROOT/'submission3/helpers/compiled_solution.py').read_text()
    old='output[k] = scales[k]*np.sign(value[k])*np.abs(value[k])**powers[k]'
    assert old in source
    source=source.replace(old,'output[k] = value[k]').replace('return self.output.copy() if point.need_prediction else None',
                  'return self.output if point.need_prediction else None')
    (stage/'encoder.py').write_text(source)
    shutil.copy2(ROOT/'submission6/helpers/folded_solution.py',stage/'solution.py')
    for file in ('solution.py','encoder.py'):ast.parse((stage/file).read_text(),feature_version=(3,11))
    model=load(stage,'rich_candidate')
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet')
    stats=[];saved=None
    started=time.perf_counter();model.predict(DataPoint(-1,0,False,np.zeros(112,np.float32)))
    compilation=time.perf_counter()-started
    for group in (0,1,100,101):
        data=extract(group,'valid',True)
        tab=pf.read_row_group(group,columns=FEATURE_COLUMNS,use_threads=False)
        x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        raw=data['raw']+(data['rich']@coef)*np.array([c['blend'] for c in params],np.float32)
        expected=np.empty_like(raw)
        for k,c in enumerate(params):expected[:,k]=c['scale']*np.sign(raw[:,k])*np.abs(raw[:,k])**c['power']
        actual=np.zeros_like(raw);start=time.perf_counter()
        for step,row in enumerate(x):
            value=model.predict(DataPoint(group,step,step>=99,row))
            if step<99:assert value is None
            else:
                assert value.shape==(2,) and value.dtype==np.float32 and np.isfinite(value).all()
                actual[step]=value
        elapsed=time.perf_counter()-start
        np.testing.assert_allclose(actual[99:],expected[99:],atol=1e-4,rtol=1e-4)
        stats.append(dict(group=group,microseconds_per_row=elapsed*50,max_error=float(np.max(np.abs(actual[99:]-expected[99:])))))
        if group==0:saved=(x.copy(),actual.copy())
        print(json.dumps(stats[-1]),flush=True)
    for step,row in enumerate(saved[0][:1000]):
        value=model.predict(DataPoint(0,step,step>=99,row))
        if step>=99:np.testing.assert_array_equal(value,saved[1][step])
    verification=dict(rows_checked=80000,comparisons=stats,compile_seconds=compilation,
                      warmup_reset_determinism='passed',python_3_11_syntax='passed',
                      runtime_note='Windows callback estimate, excluding dataset loading; server runtime unknown')
    metadata=dict(training=training,validation=report,previous_public_score=.65301,new_public_score='unknown',
                  source='submission4 frozen weights plus newly trained first-layer/temporal readout',
                  family=family,implementation='Algebraically folded readout and projected EMA states; float32 equivalence checked against the unfused batch reference',
                  features=['constant','two raw submission4 predictions','first GRU state','squared first GRU state',
                            'one-step clipped input change','clipped input minus EMA8','clipped input minus EMA128',
                            'clipped input minus EMA2048'],
                  causal=True,sequence_reset=True,training_or_scoring_mask_is_input=False,
                  artifacts_sha256={file:hashlib.sha256((stage/file).read_bytes()).hexdigest()
                                    for file in ('solution.py','encoder.py','weights.npz','readout.npz')})
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2));(stage/'verification.json').write_text(json.dumps(verification,indent=2))
    if not final:return
    output=ROOT/'submission6_fast.zip'
    names=('solution.py','encoder.py','weights.npz','readout.npz','MODEL.json','verification.json')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for file in names:z.write(stage/file,file)
    assert output.stat().st_size<20000000
    isolated=RUN/'isolated';isolated.mkdir(exist_ok=True)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None;z.extractall(isolated)
    independent=load(isolated,'isolated_rich')
    for step,row in enumerate(saved[0][:1000]):
        value=independent.predict(DataPoint(0,step,step>=99,row))
        if step>=99:np.testing.assert_array_equal(value,saved[1][step])
    for file in names:shutil.copy2(stage/file,ROOT/'submission6'/file)
    summary=dict(archive=str(output),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 isolated_zip='passed',validation=report,verification=verification)
    (RUN/'final_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='final');p.add_argument('--final',action='store_true')
    p.add_argument('--family',choices=['rich','adapt'],default='rich');a=p.parse_args();package(a.name,a.final,a.family)
