"""Fit a causal, target-weighted readout of the public GRU on all training rows.

Training streams complete Parquet sequences. No targets or scoring masks are
used as features. Validation is kept separate, with a fixed selection/audit split.
The original recurrent weights are frozen; the new readout is actually fitted.
"""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
import pyarrow.parquet as pq
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, validate_sequence, weighted_pearson

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs' / 'temporal_readout'
HIDDEN_OUTPUT = '/blocks.1/gru/Transpose_output_0'


def backbone():
    model = onnx.load(ROOT / 'baseline' / 'baseline.onnx')
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_param = 'steps'
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_param = 'steps'
    model.graph.output.append(helper.make_tensor_value_info(
        HIDDEN_OUTPUT, TensorProto.FLOAT, [1, 'steps', 128]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])


def extract(session, x):
    zeros = np.zeros((1, 1, 128), np.float32)
    outputs = session.run(['prediction', HIDDEN_OUTPUT],
                         {'features': x[None], 'hidden_0': zeros, 'hidden_1': zeros})
    base, hidden = outputs[0][0], outputs[1][0]
    clipped = np.clip(x, -6, 6)
    parts = [np.ones((len(x), 1), np.float32), clipped, hidden]
    for span in (32, 512):
        alpha = 2.0 / (span + 1)
        # Initialize at the first observation, reset at each sequence boundary.
        ema, _ = lfilter([alpha], [1, -(1-alpha)], clipped, axis=0,
                         zi=((1-alpha)*clipped[:1]).astype(np.float64))
        parts.append((clipped-ema).astype(np.float32))
    a = clipped[:, 104:112]
    parts += [(a < -5).astype(np.float32), (a*a).astype(np.float32),
              (a[:,:,None]*base[:,None,:]).reshape(len(x),16)]
    # Nonlinear state features let the readout distinguish recurrent regimes.
    parts.append(hidden*hidden)
    return np.concatenate(parts, axis=1).astype(np.float32), base


def init_worker(path):
    global _pf, _session, _limits, _projection
    _limits = threadpool_limits(limits=1)
    _pf = pq.ParquetFile(path)
    _session = backbone()
    projection_path=RUN/'projection.npy'
    _projection=np.load(projection_path) if projection_path.exists() else None


def read_group(pf, group):
    table = pf.read_row_group(group, use_threads=False)
    seq, need = validate_sequence(table)
    x = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    y = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f'nonfinite input or target in group {group}')
    return table, seq, need, x, y


def fit_batch(groups):
    aa = bb = None
    rows = 0
    started = time.perf_counter()
    for group in groups:
        table, seq, need, x, y = read_group(_pf, group)
        features, _ = extract(_session, x)
        f = features[need]
        if _projection is not None:
            f=f@_projection
        target = np.clip(y[need], -2, 2)
        if aa is None:
            aa = np.zeros((2, f.shape[1], f.shape[1]), np.float64)
            bb = np.zeros((2, f.shape[1]), np.float64)
        for k in range(2):
            weight = np.abs(target[:,k])
            fw = f * np.sqrt(weight[:,None])
            aa[k] += fw.T @ fw
            bb[k] += f.T @ (weight * target[:,k])
        rows += len(f)
    return groups, aa, bb, rows, time.perf_counter()-started


def save_stats(path, a, b, done, rows):
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, a=a, b=b, groups=np.asarray(sorted(done)), rows=rows)
    # Windows scanners can briefly hold an otherwise complete checkpoint open.
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5)


def feature_names():
    return (['intercept']+FEATURE_COLUMNS+[f'gru_state_{i}' for i in range(128)]+
            [f'{c}_minus_ema32' for c in FEATURE_COLUMNS]+
            [f'{c}_minus_ema512' for c in FEATURE_COLUMNS]+
            [f'a{i}_below_minus5' for i in range(8)]+[f'a{i}_squared' for i in range(8)]+
            [f'a{i}_times_baseline_t{k}' for i in range(8) for k in range(2)]+
            [f'gru_state_{i}_squared' for i in range(128)])


def fit(args):
    RUN.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(ROOT/'datasets/train.parquet')
    n = pf.num_row_groups
    del pf
    order = np.random.default_rng(20261010).permutation(n).tolist()
    if args.limit:
        order = order[:args.limit]
    path = RUN/'training_stats.npz'
    done, rows, a, b = set(), 0, None, None
    if path.exists():
        with np.load(path) as old:
            a,b = old['a'],old['b']
            done = set(old['groups'].tolist())
            rows = int(old['rows'])
    remaining = [g for g in order if g not in done]
    batches = [remaining[i:i+args.batch] for i in range(0,len(remaining),args.batch)]
    start = time.perf_counter()
    print(json.dumps({'event':'start','remaining_groups':len(remaining),'completed_groups':len(done),
                      'workers':args.workers,'rows_already_trained':rows}),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(str(ROOT/'datasets/train.parquet'),)) as pool:
        for batch, ai, bi, nr, seconds in pool.map(fit_batch, batches):
            if a is None:
                a,b = ai,bi
            else:
                a += ai
                b += bi
            done.update(batch)
            rows += nr
            save_stats(path,a,b,done,rows)
            print(json.dumps({'event':'fit','completed_groups':len(done),'training_rows':rows,
                              'elapsed_seconds':round(time.perf_counter()-start,1),
                              'worker_batch_seconds':round(seconds,1)}),flush=True)
    solve()


def solve():
    with np.load(RUN/'training_stats.npz') as data:
        a,b,groups,rows = data['a'],data['b'],data['groups'],int(data['rows'])
    expected_groups = pq.ParquetFile(ROOT/'datasets/train.parquet').num_row_groups
    complete = np.array_equal(np.sort(groups), np.arange(expected_groups))
    assert rows == len(groups) * (20000 - 99), 'Training row coverage mismatch'
    projection_path=RUN/'projection.npy'
    projection=np.load(projection_path) if projection_path.exists() else None
    candidates = {}
    # Fixed candidates: stronger regularization guards against correlated features.
    for ridge in (0.0001,0.001,0.01,0.1):
        coefficients = []
        for k in range(2):
            norm = np.sqrt(np.maximum(np.diag(a[k]), 1e-8))
            gram = a[k]/norm[:,None]/norm[None,:]
            rhs = b[k]/norm
            regularizer = np.eye(len(norm))*ridge
            regularizer[0,0] = 0
            coefficients.append(np.linalg.solve(gram+regularizer,rhs)/norm)
        coef=np.stack(coefficients,axis=1)
        if projection is not None:
            coef=projection@coef
        candidates[f'ridge_{ridge}'] = coef.astype(np.float32)
    np.savez(RUN/'readouts.npz',**candidates)
    da,db,diagnostic_groups=a,b,len(groups)
    if a.shape[-1]!=625:
        with np.load(RUN/'full_feature_prefix_stats.npz') as prefix:
            da,db=prefix['a'],prefix['b']
            diagnostic_groups=len(prefix['groups'])
    diagnostics={'training_sequences_analyzed':diagnostic_groups,
                 'note':'Readout inputs, including raw-feature clipping to [-6,6]. '
                        'Diagnostics use the pre-projection training prefix, not validation.'}
    for k in range(2):
        mean=da[k,0]/da[k,0,0]
        std=np.sqrt(np.maximum(np.diag(da[k])/da[k,0,0]-mean*mean,0))
        covariance=db[k]/da[k,0,0]-mean*db[k,0]/da[k,0,0]
        association=covariance/np.maximum(std,1e-8)
        diagnostics[f't{k}']={
            'note':'Training-only statistics weighted by absolute clipped target',
            'raw_features_highest_std':[
                {'feature':FEATURE_COLUMNS[i],'weighted_std':float(std[1+i])}
                for i in np.argsort(std[1:113])[-10:][::-1]],
            'raw_features_highest_abs_standardized_covariance':[
                {'feature':FEATURE_COLUMNS[i],
                 'weighted_covariance_divided_by_feature_std':float(association[1+i])}
                for i in np.argsort(np.abs(association[1:113]))[-10:][::-1]]}
    (RUN/'training_feature_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    (RUN/'feature_names.json').write_text(json.dumps(feature_names(),indent=2))
    (RUN/'training_coverage.json').write_text(json.dumps({
        'training_sequences':len(groups),'training_target_rows':rows,
        'feature_rows_processed':len(groups)*20000,'all_training_sequences':complete,
        'warmup_rows_used_for_context':len(groups)*99,'frozen_pretrained_backbone':True,
        'trained_parameters':'weighted ridge readout of causal and GRU features',
        'feature_count':625,'fitted_dimension':a.shape[-1],
        'projection_fitted_on_training_only':projection is not None},indent=2))


def eval_batch(groups):
    readouts = dict(np.load(RUN/'readouts.npz'))
    records = []
    for group in groups:
        table, seq, need, x, y = read_group(_pf,group)
        f,base = extract(_session,x)
        mask = need & table['is_scored'].to_numpy().astype(bool)
        rec = {'group':group,'y':y[mask],'base':base[mask],
               'all_y':y[need][::20],'all_base':base[need][::20]}
        for key,coef in readouts.items():
            pred = f@coef
            rec[key] = pred[mask]
            rec['all_'+key] = pred[need][::20]
        records.append(rec)
    return records


def evaluate(args):
    pf = pq.ParquetFile(ROOT/'datasets/valid.parquet')
    n = pf.num_row_groups
    del pf
    groups = np.random.default_rng(816).permutation(n).tolist()
    if args.limit:
        groups=groups[:args.limit]
    batches=[groups[i:i+args.batch] for i in range(0,len(groups),args.batch)]
    records=[]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,
                             initargs=(str(ROOT/'datasets/valid.parquet'),)) as pool:
        for chunk in pool.map(eval_batch,batches):
            records.extend(chunk)
            print(json.dumps({'event':'validation','groups':len(records),
                              'elapsed_seconds':round(time.perf_counter()-start,1)}),flush=True)
    records.sort(key=lambda r:r['group'])
    keys=[k for k in records[0] if k!='group']
    flat={k:np.concatenate([r[k] for r in records]) for k in keys}
    flat['group']=np.concatenate([np.full(len(r['y']),r['group']) for r in records])
    flat['all_group']=np.concatenate([np.full(len(r['all_y']),r['group']) for r in records])
    np.savez(RUN/'validation_predictions.npz',**flat)
    select()


def pair_score(y,p):
    return [weighted_pearson(y[:,k],p[:,k]) for k in range(2)]


def select():
    data=dict(np.load(RUN/'validation_predictions.npz'))
    selection=data['group']%2==0
    audit=~selection
    report={'baseline':{},'candidates':[]}
    for name,mask in [('selection',selection),('audit',audit),('full',np.ones(len(selection),bool))]:
        report['baseline'][name]=pair_score(data['y'][mask],data['base'][mask])
    # Tune only on selection groups. Report the untouched audit half afterwards.
    chosen={'targets':{}}
    pred=np.empty_like(data['base'])
    all_pred=np.empty_like(data['all_base'])
    for k in range(2):
        best=(-np.inf,None)
        y_selection=data['y'][selection,k]
        for key in [name for name in data if name.startswith('ridge_')]:
            for blend in (0.25,0.5,0.75,1.0):
                p=(1-blend)*data['base'][selection,k]+blend*data[key][selection,k]
                # Scaling controls clipping; it is not a new source of signal.
                for scale in (0.75,1.0,1.25):
                    score=weighted_pearson(y_selection,p*scale)
                    report['candidates'].append({'target':f't{k}','readout':key,
                                                 'blend':blend,'scale':scale,'selection':score})
                    if score>best[0]:
                        best=(score,(key,blend,scale))
        key,blend,scale=best[1]
        chosen['targets'][f't{k}']={'readout':key,'blend':blend,'scale':scale}
        pred[:,k]=((1-blend)*data['base'][:,k]+blend*data[key][:,k])*scale
        all_pred[:,k]=((1-blend)*data['all_base'][:,k]+blend*data['all_'+key][:,k])*scale
    for name,mask in [('selection',selection),('audit',audit),('full',np.ones(len(selection),bool))]:
        chosen[name]=pair_score(data['y'][mask],pred[mask])
    chosen['alternate_moments']=pair_score(data['all_y'],all_pred)
    report['baseline']['alternate_moments']=pair_score(data['all_y'],data['all_base'])
    report['chosen']=chosen
    report['validation_sequences']=len(np.unique(data['group']))
    report['scored_rows']=len(data['y'])
    (RUN/'validation_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='candidates'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['fit','evaluate','solve','select','compress'])
    parser.add_argument('--pause-pid',type=int)
    parser.add_argument('--limit',type=int,default=0,help='0 means ALL sequences')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--batch',type=int,default=8)
    args=parser.parse_args()
    threadpool_limits(limits=1)
    if args.action=='fit': fit(args)
    elif args.action=='evaluate': evaluate(args)
    elif args.action=='solve': solve()
    elif args.action=='select': select()
    else:
        from submission2.helpers.compress_training import compress
        compress(args.pause_pid)
