"""Independent Torch/ONNX feature and LightGBM forecasts for four full sequences."""
from common import *
from audit import Frozen as Candidate
from submission28.helpers.prepare import Frozen as Backbone
from submission22.helpers.core import pack
from innovation_data import changes


def references():
    model=Candidate();backbone=Backbone()
    use_new=json.loads((RUN/'deployment_decision.json').read_text())['use_new_model']
    for g in (1,2,101,1001):
        path=RUN/f'independent_{g}.npz'
        if path.exists():continue
        with np.load(ROOT/f'runs/v43_47_batch/independent_{g}.npz') as z:
            x,y,mask,prior=z['x'],z['y'],z['mask'],z['reference42']
        if use_new:
            rows=np.arange(len(x),dtype=np.int64)
            d=backbone.extract(x,y,mask,rows,'valid')
            f=np.column_stack((d['n'],d['current'])).astype(np.float32)
            with torch.no_grad():raw=backbone.head(torch.from_numpy(f),torch.from_numpy(d['base9'])).numpy()
            base=d['base9'];p14=(base+np.array([.25,.125],np.float32)*(raw-base))*np.array([1.5,1.25],np.float32)
            packed=pack(f,d['hidden'],p14);z=np.clip((packed-backbone.mean)/backbone.std,-8,8)
            data=dict(q=np.rint(z*128).astype(np.int16),base=p14,
                linear=(z@backbone.coef[:,:922].T+backbone.coef[:,922]).astype(np.float32))
            innov=changes(x,rows,backbone.norm['std']) if model.innovation else None
            pred,ref=model.predict(data,innov)
            keep=mask&(np.arange(len(x))>=99)
            impact=score(moments(y[keep],ref[keep]))-score(moments(y[keep],prior[keep]))
            assert abs(impact).max()<2e-6,(g,impact)
        else:pred=prior.copy()
        np.savez(path,x=x,y=y,mask=mask,expected=pred,reference42=prior)
        event('independent_reference_ready',group=g,rows=len(x),use_new_model=use_new)


if __name__=='__main__':
    setup(2);references()
