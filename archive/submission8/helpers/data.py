"""Train-only normalization and independent sequence splits for a new backbone."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import lfilter
from utils import FEATURE_COLUMNS,TARGET_COLUMNS
RUN=ROOT/'runs/v8_tcn'
FEATURES=344


def splits():
    order=np.random.default_rng(82101).permutation(10607)
    return order[1061:],order[:1061]


class Reader:
    def __init__(self,split):
        self.pf=pq.ParquetFile(ROOT/'datasets'/f'{split}.parquet')
    def read(self,group):
        tab=self.pf.read_row_group(int(group),columns=FEATURE_COLUMNS+list(TARGET_COLUMNS)+['is_scored'] if 'is_scored' in self.pf.schema_arrow.names else FEATURE_COLUMNS+list(TARGET_COLUMNS),use_threads=False)
        x=np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        y=np.clip(np.column_stack([tab[c].to_numpy() for c in TARGET_COLUMNS]),-2,2).astype(np.float32)
        assert x.shape==(20000,112) and y.shape==(20000,2)
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite data')
        mask=tab['is_scored'].to_numpy().astype(bool) if 'is_scored' in tab.column_names else np.arange(20000)>=99
        return x,y,mask


def normalizer(reader=None):
    RUN.mkdir(parents=True,exist_ok=True);path=RUN/'normalizer.npz'
    if path.exists():return dict(np.load(path))
    reader=reader or Reader('train');fit,_=splits();total=np.zeros(112);squared=np.zeros(112);count=0
    for pos,g in enumerate(fit[:128]):
        x,_,_=reader.read(g);x=np.clip(x[99::20],-6,6).astype(np.float64)
        total+=x.sum(0);squared+=(x*x).sum(0);count+=len(x)
        if (pos+1)%32==0:print(json.dumps(dict(phase='normalizer',sequences=pos+1)),flush=True)
    mean=total/count;std=np.sqrt(np.maximum(squared/count-mean*mean,.0025))
    np.savez(path,mean=mean.astype(np.float32),std=std.astype(np.float32),groups=fit[:128])
    (RUN/'split.json').write_text(json.dumps(dict(seed=82101,fit_sequences=len(fit),original_train_holdout_sequences=1061,
        holdout_groups=splits()[1].tolist(),normalization_sequences=128,normalization_rows=count,
        normalization_source='Only the new-model fit split; no labels or supplied-validation statistics'),indent=2))
    return dict(np.load(path))


def features(x,norm):
    x=np.clip(x,-6,6);parts=[(x-norm['mean'])/norm['std']]
    for span in (16,256):
        alpha=2./(span+1)
        avg,_=lfilter([alpha],[1.,-(1-alpha)],x,axis=0,zi=(1-alpha)*x[:1].astype(np.float64))
        parts.append(((x-avg)/norm['std']).astype(np.float32))
    result=np.column_stack([np.clip(np.concatenate(parts,axis=1),-8,8),(x[:,104:112]<-5).astype(np.float32)])
    # Quiet trade fields can leave decaying float32 subnormals. Remove values
    # far below useful forecast precision rather than relying on CPU FP flags.
    result[np.abs(result)<np.float32(1e-30)]=0
    assert result.shape==(20000,FEATURES)
    return result.astype(np.float32)
