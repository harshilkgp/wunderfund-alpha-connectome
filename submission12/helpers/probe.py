"""Verify nonzero latent-fusion predictions against independent full rollouts."""
from core import *
from threadpoolctl import threadpool_limits
from submission12.helpers.bundle import export,load
from utils import DataPoint


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    torch.manual_seed(120204);model=FusionNet(dict(mean=np.zeros(DIM,np.float32),std=np.ones(DIM,np.float32)));model.eval()
    with torch.no_grad():model.l2.weight.normal_(std=.02);model.l2.bias.normal_(std=.01);model.skip.weight.normal_(std=.001)
    stage=RUN/'probe';export(model,dict(scales=[.75,.5],powers=[.85,1.15]),stage);online=load(stage)
    engine=Extractor();reader=Reader('valid');records=[]
    for group in (0,101):
        torch.set_flush_denormal(True);x,_,_=reader.read(group);f,base=engine.extract(x,np.arange(20000))
        with torch.no_grad():raw=model(torch.from_numpy(f),torch.from_numpy(base)).numpy()
        expected=calibrate(raw,dict(scales=[.75,.5],powers=[.85,1.15]));actual=np.zeros_like(expected)
        torch.set_flush_denormal(False)
        for j,row in enumerate(x):
            p=online.predict(DataPoint(group,j,j>=99,row))
            if j<99:assert p is None
            else:actual[j]=p
        np.testing.assert_allclose(actual[99:],expected[99:],atol=2e-4,rtol=2e-4)
        record=dict(group=group,max_error=float(abs(actual[99:]-expected[99:]).max()));records.append(record);print(json.dumps(record),flush=True)
    (RUN/'probe.json').write_text(json.dumps(dict(nonzero_new_head=True,rows=40000,sequences=records),indent=2))


if __name__=='__main__':main()
