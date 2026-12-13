"""Export, verify and package the independently audited submission7 candidate."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse,ast,hashlib,importlib.util,json,shutil,time,zipfile
import numpy as np
from threadpoolctl import threadpool_limits
from utils import DataPoint,FEATURE_COLUMNS,weighted_pearson
RUN=ROOT/'runs/v7_adapt_tree';AUDIT=ROOT/'runs/v7_adapt_audit'


def export(name):
    import lightgbm as lgb
    stage=ROOT/'submission7'
    frozen=AUDIT/f'{name}_frozen_selection.json'
    config=json.loads((frozen if frozen.exists() else RUN/f'{name}_selection.json').read_text())
    arrays={k:[] for k in ('roots','targets','left','right','features','thresholds','leaves')}
    def add(node):
        ix=len(arrays['features'])
        for k in ('left','right','features'):arrays[k].append(-1)
        arrays['thresholds'].append(0.);arrays['leaves'].append(0.)
        if 'leaf_value' in node:arrays['leaves'][ix]=node['leaf_value']
        else:
            assert node['decision_type']=='<='
            arrays['features'][ix]=node['split_feature'];arrays['thresholds'][ix]=node['threshold']
            arrays['left'][ix]=add(node['left_child']);arrays['right'][ix]=add(node['right_child'])
        return ix
    forest=[]
    for k in range(2):
        if config['targets'][k]['blend']==0:continue
        model=lgb.Booster(model_file=str(RUN/f'{name}_t{k}.txt'))
        for tree in model.dump_model()['tree_info']:
            arrays['roots'].append(add(tree['tree_structure']));arrays['targets'].append(k)
            forest.append((k,tree['tree_structure']))
    source=['#ifdef _WIN32','#define EXPORT __declspec(dllexport)','#else','#define EXPORT','#endif','']
    parts=[]
    def emit(node,target,indent):
        pad=' '*indent
        if 'leaf_value' in node:return [pad+f'r{target} += {float(node["leaf_value"])!r};']
        return [pad+f'if (g[{int(node["split_feature"])}] <= {float(node["threshold"])!r}) {{',
                *emit(node['left_child'],target,indent+4),pad+'} else {',*emit(node['right_child'],target,indent+4),pad+'}']
    for start in range(0,len(forest),16):
        fn=f'part_{start//16}';parts.append(fn)
        source.extend([f'__attribute__((noinline)) static void {fn}(const float *g,double *out) {{','    double r0=0.0,r1=0.0;'])
        for target,tree in forest[start:start+16]:source.extend(emit(tree,target,4))
        source.extend(['    out[0]+=r0;out[1]+=r1;','}',''])
    source.extend(['EXPORT void predict_forest(const float *g,double *out) {','    out[0]=0.0;out[1]=0.0;'])
    for fn in parts:source.append(f'    {fn}(g,out);')
    source.extend(['}',''])
    (stage/'forest.c').write_text('\n'.join(source))
    arrays={k:np.asarray(v,np.float64 if k in ('thresholds','leaves') else np.int32) for k,v in arrays.items()}
    internal=np.flatnonzero(arrays['features']>=0);terminal=np.flatnonzero(arrays['features']<0)
    remap=np.empty(len(arrays['features']),np.int32);remap[internal]=np.arange(len(internal));remap[terminal]=-1-np.arange(len(terminal))
    nodes=np.zeros(len(internal),dtype=[('feature','<i4'),('left','<i4'),('right','<i4'),('threshold','<f4')])
    nodes['feature']=arrays['features'][internal]
    nodes['left']=remap[arrays['left'][internal]];nodes['right']=remap[arrays['right'][internal]]
    exact=arrays['thresholds'][internal];cutoff=exact.astype(np.float32)
    up=cutoff.astype(np.float64)>exact
    cutoff[up]=np.nextafter(cutoff[up],np.float32(-np.inf))
    nodes['threshold']=cutoff
    def depth(node):
        return 0 if arrays['features'][node]<0 else 1+max(depth(arrays['left'][node]),depth(arrays['right'][node]))
    arrays.update(packed_roots=remap[arrays['roots']],packed_nodes=nodes,packed_leaves=arrays['leaves'][terminal],
                  max_depth=np.int32(max(depth(int(r)) for r in arrays['roots'])))
    with np.load(ROOT/'runs/selection_v4/submission4_compiled/weights.npz') as d:
        arrays.update(coef4=d['coef'],head4=d['head2'],bias4=d['bias2'])
        with np.load(ROOT/'submission6/weights.npz') as e:
            for key in ('w0','w1','r0','r1','b0','b1','head0','head1','bias0','bias1'):
                np.testing.assert_array_equal(d[key],e[key])
    arrays.update(bases=np.array([6 if c['base']=='submission6' else 4 for c in config['targets']],np.int32),
                  blends=np.array([c['blend'] for c in config['targets']],np.float64))
    np.savez_compressed(stage/'trees.npz',**arrays)
    shutil.copy2(ROOT/'submission6/weights.npz',stage/'weights.npz')
    for source,dest in [('final_solution.py','solution.py'),('runtime_buffered.py','encoder.py'),('tree_runtime.py','tree_features.py'),('native_forest.py','forest.py')]:
        shutil.copy2(stage/'helpers'/source,stage/dest)
    report_path=AUDIT/f'{name}_report.json'
    report=json.loads(report_path.read_text()) if report_path.exists() else dict(
        training=json.loads((RUN/f'{name}_selection.json').read_text()),scores={},heldout_sequences=None)
    metadata=dict(candidate='submission7',model_name=name,training=report['training'],
        selected_targets=config['targets'],validation=report['scores'],
        holdout_sequences=report['heldout_sequences'],tree_count=len(arrays['roots']),
        node_count=len(arrays['features']),public_leaderboard_score=None,
        requested_public_score=.665,requested_score_verified=False,
        feature_inputs='Only current and preceding 112-feature rows in the same sequence',
        validation_limitation='Training valid groups%4==0 excluded. Selection%4==2; audit odd. Supplied validation has been repeatedly inspected in previous development.',
        runtime_requirements=['numpy','scipy (Numba BLAS support)','numba==0.67.0','threadpoolctl','cc or gcc (provided by scoring container build-essential)'])
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    return stage


def load(stage):
    sys.path.insert(0,str(stage))
    for name in ('encoder','tree_features','forest'):
        existing=sys.modules.get(name);expected=stage/f'{name}.py'
        if expected.exists() and existing is not None and Path(getattr(existing,'__file__','')).resolve()!=expected.resolve():
            sys.modules.pop(name,None)
    spec=importlib.util.spec_from_file_location('submission7_isolated',stage/'solution.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.pop(0);return module,module.PredictionModel()


def verify(stage,name):
    import pyarrow.parquet as pq
    import lightgbm as lgb
    from submission6.helpers.features import extract,LOCAL
    from submission7.helpers.tree_features import extract as tree_extract
    threadpool_limits(1)
    module,model=load(stage)
    with np.load(ROOT/'submission6/readout.npz') as d:adapt={k:d[k] for k in d.files}
    boosters=[lgb.Booster(model_file=str(RUN/f'{name}_t{k}.txt')) for k in range(2)]
    records=[]
    start=time.perf_counter();model.predict(DataPoint(-1,0,False,np.zeros(112,np.float32)))
    compilation=time.perf_counter()-start
    saved=None
    for group in (1,2,101,1001):
        d=extract(group,'valid',rich=True);raw4=d['raw'];raw6=raw4+d['rich']@adapt['coef']*adapt['blends']
        pf=LOCAL.files['valid']
        tab=pf.read_row_group(group,columns=FEATURE_COLUMNS,use_threads=False)
        x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        features=np.column_stack([tree_extract(x),raw4]);tree=np.column_stack([m.predict(features,num_threads=1) for m in boosters])
        expected=np.empty_like(raw4)
        for k in range(2):
            z=(raw6[:,k] if model.bases[k]==6 else raw4[:,k])+model.blends[k]*tree[:,k]
            expected[:,k]=(1.5 if k==0 else 1.)*np.sign(z)*abs(z)**(1. if k==0 else .85)
        for row in (99,1000,10000,19999):
            exact=module.tree_values(features[row],*model.trees)
            packed=module.packed_values(features[row],*model.packed)
            np.testing.assert_array_equal(exact,packed)
            np.testing.assert_allclose(module.forest_values(features[row]),exact,atol=1e-12,rtol=1e-12)
            for k in range(2):
                if model.blends[k]!=0:np.testing.assert_allclose(exact[k],tree[row,k],atol=1e-9,rtol=1e-9)
        actual=np.zeros_like(expected);stream_features=np.zeros_like(features);feature_error=0.;start=time.perf_counter()
        for step,row in enumerate(x):
            value=model.predict(DataPoint(group,step,step>=99,row))
            if step<99:assert value is None
            else:
                assert value.shape==(2,) and value.dtype==np.float32 and np.isfinite(value).all()
                actual[step]=value
                stream_features[step]=model.tree_features
            if step in (99,1000,10000,19999):
                feature_error=max(feature_error,float(np.max(np.abs(model.tree_features-features[step]))))
                np.testing.assert_allclose(model.tree_features,features[step],atol=1e-4,rtol=1e-4)
        seconds=time.perf_counter()-start;err=np.max(np.abs(actual[99:]-expected[99:]),axis=1)
        drift=max(abs(weighted_pearson(d['y'][d['scored'],k],actual[d['scored'],k])-
                      weighted_pearson(d['y'][d['scored'],k],expected[d['scored'],k])) for k in range(2))
        rec=dict(group=group,max_prediction_error=float(err.max()),fraction_above_1e_4=float(np.mean(err>1e-4)),
                 mean_prediction_error=float(err.mean()),prediction_error_quantiles=np.quantile(err,[.5,.99,.999]).tolist(),
                 max_feature_error=feature_error,max_metric_drift=drift,microseconds_per_row=seconds/20000*1e6)
        records.append(rec);print(json.dumps(rec),flush=True)
        # Compare every streaming feature vector to the vectorized reference.
        np.testing.assert_allclose(stream_features[99:],features[99:],atol=1e-4,rtol=1e-4)
        reproduced=np.column_stack([m.predict(stream_features[99:],num_threads=1) for m in boosters])
        corrected=expected[99:].copy()
        for k in range(2):
            z=(raw6[99:,k] if model.bases[k]==6 else stream_features[99:,324+k])+model.blends[k]*reproduced[:,k]
            corrected[:,k]=(1.5 if k==0 else 1.)*np.sign(z)*abs(z)**(1. if k==0 else .85)
        rec['max_error_after_matching_tree_features']=float(np.max(np.abs(corrected-actual[99:])))
        print(json.dumps({'tree_feature_diagnostic':rec}),flush=True)
        assert rec['max_error_after_matching_tree_features']<1e-4,rec
        assert np.mean(err>1e-4)<.01,rec
        assert err.mean()<1e-4 and err.max()<.05,rec
        assert drift<1e-4,(group,drift)
        if group==1:saved=(x[:2000].copy(),actual[:2000].copy())
    for step,row in enumerate(saved[0]):
        p=model.predict(DataPoint(1,step,step>=99,row))
        if step>=99:np.testing.assert_array_equal(p,saved[1][step])
    for file in stage.glob('*.py'):ast.parse(file.read_text(),feature_version=(3,11))
    result=dict(rows_checked=80000,sequence_results=records,compilation_seconds=compilation,
                warmup_reset_repeatability='passed',python_3_11_syntax='passed',
                runtime_note='Local Windows callback timing excludes loading/scorer overhead and is not a server runtime guarantee.')
    (stage/'verification.json').write_text(json.dumps(result,indent=2));return result


def package(stage,name):
    report=json.loads((AUDIT/f'{name}_report.json').read_text())
    assert report['all_intended_heldout_sequences']
    for split in ('audit_official','heldout_combined_official','audit_alternate'):
        assert report['scores'][split]['models']['selected_tree']['gain_vs_submission6']>0,split
    metadata=json.loads((stage/'MODEL.json').read_text())
    for exported,audited in zip(metadata['selected_targets'],report['config']['targets']):
        assert exported['base']==audited['base'] and exported['blend']==audited['blend']
    metadata['validation']=report['scores'];metadata['holdout_sequences']=report['heldout_sequences']
    metadata['selected_targets']=report['config']['targets']
    (stage/'MODEL.json').write_text(json.dumps(metadata,indent=2))
    files=['solution.py','encoder.py','tree_features.py','forest.py','forest.c','weights.npz','trees.npz','MODEL.json','verification.json']
    archive=ROOT/'submission7.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for file in files:z.write(stage/file,file)
    assert archive.stat().st_size<=20_000_000
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;assert set(z.namelist())==set(files)
        isolated=ROOT/'runs/v7_pack/isolated';isolated.mkdir(exist_ok=True,parents=True);z.extractall(isolated)
    _,a=load(stage);_,b=load(isolated)
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(ROOT/'datasets/valid.parquet');tab=pf.read_row_group(101,columns=FEATURE_COLUMNS,use_threads=False)
    x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    for step,row in enumerate(x):
        point=DataPoint(101,step,step>=99,row);pa=a.predict(point);pb=b.predict(point)
        if step>=99:np.testing.assert_array_equal(pa,pb)
        else:assert pa is None and pb is None
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                isolated_archive_comparison_rows=20000,isolated_import='passed',zip_integrity='passed')
    (ROOT/'runs/v7_pack/manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='final');p.add_argument('--publish',action='store_true');a=p.parse_args()
    stage=export(a.name);verify(stage,a.name)
    if a.publish:package(stage,a.name)
