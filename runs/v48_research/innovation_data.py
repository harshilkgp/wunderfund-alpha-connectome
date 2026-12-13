"""One-event feature changes: causal, order-free, and label-free at inference."""
from pathlib import Path
import sys,os,json,time,gc,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS,TARGET_COLUMNS
RUN=Path(__file__).resolve().parent


def write(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(temp,path)


def event(phase,**extra):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    write(RUN/'innovation_status.json',d);print(json.dumps(d),flush=True)


def changes(x,rows,std):
    rows=np.asarray(rows,np.int64)
    current=np.clip(x[rows],-6,6).astype(np.float32)
    previous=np.clip(x[np.maximum(rows-1,0)],-6,6).astype(np.float32)
    delta=np.clip((current-previous)/std,-8,8)
    return np.rint(delta*np.float32(1024)).astype(np.int16)


class Reader:
    def __init__(self,source):
        self.pf=pq.ParquetFile(ROOT/f'datasets/{source}.parquet')
        with np.load(ROOT/'submission42/spectral_weights.npz') as z:self.std=z['std'].copy()
        self.source=source

    def read(self,g,need_y=True):
        columns=FEATURE_COLUMNS+(list(TARGET_COLUMNS) if need_y else [])+(['is_scored'] if self.source=='valid' else [])
        tab=self.pf.read_row_group(int(g),columns=columns,use_threads=False)
        x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        y=np.clip(np.column_stack([tab[c].to_numpy() for c in TARGET_COLUMNS]),-2,2).astype(np.float32) if need_y else None
        mask=tab['is_scored'].to_numpy().astype(bool) if self.source=='valid' else None
        return x,y,mask


def fit():
    path=RUN/'innovation_fit_complete.json'
    if path.exists():return
    plan=json.loads((ROOT/'runs/v21_quadratic/cache_plan.json').read_text())
    records=[r for r in plan['records'] if r['source']=='train' and r['role']=='fit']
    records+=[dict(source='valid',group=g) for g in range(0,1873,4)]
    n=1651042;dest=RUN/'innovation_fit.npy'
    out=np.load(dest,mmap_mode='r+') if dest.exists() else np.lib.format.open_memmap(dest,mode='w+',shape=(n,112),dtype=np.int16)
    yy=np.load(RUN/'broad_fit/y.npy',mmap_mode='r')
    cp=RUN/'innovation_fit_progress.json';done=0;offset=0
    if cp.exists():
        progress=json.loads(cp.read_text());done=progress['groups'];offset=progress['rows']
    reader=None;source=None;start=time.perf_counter()
    for i in range(done,len(records)):
        r=records[i]
        if source!=r['source']:
            del reader;gc.collect();reader=Reader(r['source']);source=r['source']
        x,y,mask=reader.read(r['group'])
        if source=='train':
            rows=np.sort(np.random.default_rng(210231+r['group']).choice(np.arange(99,20000),128,replace=False))
        else:
            rows=np.flatnonzero(mask&(np.arange(20000)>=99))[::2]
        q=changes(x,rows,reader.std)
        b=offset+len(rows)
        np.testing.assert_array_equal(y[rows],yy[offset:b])
        out[offset:b]=q;offset=b
        if (i+1)%64==0 or i+1==len(records):
            out.flush();write(cp,dict(groups=i+1,total_groups=len(records),rows=offset))
            event('innovation_fitting_cache',groups=i+1,total=len(records),rows=offset,
                seconds=round(time.perf_counter()-start,1))
            out._mmap.close();out=np.load(dest,mmap_mode='r+')
    assert offset==n
    out.flush();out._mmap.close();yy._mmap.close()
    write(path,dict(rows=n,features=112,definition='clip((clip(x_t,-6,6)-clip(x_t-1,-6,6))/train_std,-8,8),quantized1024',
        target_alignment='bitexact_all_fitting_rows',fitting_labels_only=True,external_data=False))
    event('innovation_fitting_cache_complete',rows=n)


def selected(g,reader):
    folder=RUN/'innovation_valid';folder.mkdir(exist_ok=True)
    path=folder/f'{g:05d}.npz'
    if path.exists():
        with np.load(path) as z:return z['q']
    x,y,mask=reader.read(g)
    alt=(np.arange(20000)>=99)&((np.arange(20000)-99)%20==0)
    rows=np.flatnonzero(mask|alt)
    with np.load(ROOT/f'runs/v25_deep_residual/features/{g:05d}.npz') as z:
        np.testing.assert_array_equal(y[rows],z['y']);np.testing.assert_array_equal(mask[rows],z['scored'])
    q=changes(x,rows,reader.std)
    np.savez(path,q=q,rows=rows.astype(np.int16))
    return q


def selection():
    reader=Reader('valid');start=time.perf_counter()
    for i,g in enumerate(range(2,1873,4)):
        selected(g,reader)
        if (i+1)%64==0 or i+1==468:
            event('innovation_selection_inputs',groups=i+1,total=468,seconds=round(time.perf_counter()-start,1))
    write(RUN/'innovation_selection_complete.json',dict(sequences=468,audit_labels_used=False,inputs='Current and previous row only'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--population',choices=('fit','selection','all'),default='all');args=p.parse_args()
    extension=dict(hypothesis='One-event stationary innovations may add information to the existing multi-scale EMA and learned temporal states',
        features='112 signed one-event changes and their absolute values; train-only input std; per-column semantics need not be known',
        fitting='Same1651042 fitting rows and source weights; labels only used to train residual trees',
        selection='Compare hidden-only and hidden-plus-innovation shallow corrections on468selection sequences',
        runtime='Gather only innovation coordinates actually used by the selected trees; update previous inputs on every row',
        audit='No audit extraction/evaluation before final freeze',external_data=False,inference_scoring_mask=False)
    if not (RUN/'innovation_plan.json').exists():write(RUN/'innovation_plan.json',extension)
    if args.population in ('fit','all'):fit()
    if args.population in ('selection','all'):selection()
